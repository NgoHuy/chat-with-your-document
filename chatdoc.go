package main

import (
	"bufio"
	"context"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"

	telegram "github.com/go-telegram/bot"
	models "github.com/go-telegram/bot/models"
	"github.com/joho/godotenv"

	"github.com/tmc/langchaingo/chains"
	"github.com/tmc/langchaingo/documentloaders"
	"github.com/tmc/langchaingo/embeddings"
	"github.com/tmc/langchaingo/llms/ollama"
	"github.com/tmc/langchaingo/prompts"
	"github.com/tmc/langchaingo/schema"
	"github.com/tmc/langchaingo/textsplitter"
	"github.com/tmc/langchaingo/vectorstores"
	"github.com/tmc/langchaingo/vectorstores/milvus"

	"github.com/milvus-io/milvus-sdk-go/v2/client"
	"github.com/milvus-io/milvus-sdk-go/v2/entity"
)

const multilingualQATemplate = `You are a helpful assistant.
Use the following pieces of context to answer the "Resolved Question" at the end.

Context:
{{.context}}

Resolved Question: {{.query}}
Original User Input: {{.original_input}}

IMPORTANT INSTRUCTION: 
1. Answer the "Resolved Question" using the "Context".
2. Your answer must be strictly in the SAME LANGUAGE as the "Original User Input".
3. If "Original User Input" is Vietnamese, answer in Vietnamese.
4. If "Original User Input" is English, answer in English.

Answer:`

const multilingualCondenseTemplate = `Given the following conversation and a follow up question, rephrase the follow up question to be a standalone question.

Chat History:
{{.chat_history}}

Follow Up Input: {{.query}}

Standalone question:`

type UserSession struct {
	CondenseChain chains.Chain
	QAChain       chains.Chain
	Retriever     schema.Retriever
	History       string
}

var userSessions = make(map[int64]*UserSession)
var sessionsMutex sync.Mutex

type RAGCore struct {
	LLMBaseURL  string
	LLMModel    string
	VectorStore vectorstores.VectorStore
}

func main() {
	if err := godotenv.Load(); err != nil {
		log.Println("Note: No .env file found, relying on system environment variables.")
	}

	llmModel := os.Getenv("LLM_MODEL_NAME")
	llmBaseURL := os.Getenv("LLM_BASE_URL")
	embeddingModel := os.Getenv("EMBEDDING_MODEL_NAME")
	telegramToken := os.Getenv("TELEGRAM_BOT_TOKEN")
	documentsDir := os.Getenv("DOCUMENT_DIR")
	if documentsDir == "" {
		documentsDir = "./documents"
	}

	ctx := context.Background()

	fmt.Println("--- Step 1: Document Loading & Splitting ---")
	checkDirectory(documentsDir)
	docs := loadAndSplitDocuments(documentsDir)

	fmt.Println("\n--- Step 2: Embedding and Vector Store Setup ---")
	store, err := setupVectorStore(ctx, docs, llmBaseURL, embeddingModel)
	if err != nil {
		log.Fatalf("Failed to setup vector store: %v", err)
	}

	ragCore := RAGCore{
		LLMBaseURL:  llmBaseURL,
		LLMModel:    llmModel,
		VectorStore: store,
	}

	if len(telegramToken) == 0 {
		fmt.Println("\n--- No Token Found: Starting CLI Mode ---")
		startChatSession(ctx, ragCore)
	} else {
		fmt.Println("\n--- Token Found: Starting Telegram Bot ---")
		startTelegramBot(ctx, telegramToken, ragCore)
	}
}

func startTelegramBot(ctx context.Context, telegramToken string, ragCore RAGCore) {
	opts := []telegram.Option{}
	bot, err := telegram.New(telegramToken, opts...)
	if err != nil {
		log.Fatalf("Failed to create Telegram bot: %v", err)
	}

	me, err := bot.GetMe(ctx)
	if err != nil || me == nil {
		log.Fatalf("Failed to fetch bot identity: %v", err)
	}
	fmt.Printf("Bot account is %s (@%s)\n", me.FirstName, me.Username)

	bot.RegisterHandler(telegram.HandlerTypeMessageText, "/start", telegram.MatchTypeExact,
		func(ctx context.Context, b *telegram.Bot, update *models.Update) {
			b.SendMessage(ctx, &telegram.SendMessageParams{
				ChatID: update.Message.Chat.ID,
				Text:   "Welcome! Ask me anything about your documents.",
			})
		})

	bot.RegisterHandler(telegram.HandlerTypeMessageText, "", telegram.MatchTypePrefix,
		ragChatHandler(ragCore, me.ID, me.Username))

	fmt.Println("Bot is ready... Press Ctrl+C to stop.")
	bot.Start(ctx)
}

func ragChatHandler(ragCore RAGCore, botID int64, botUsername string) func(ctx context.Context, b *telegram.Bot, update *models.Update) {
	return func(ctx context.Context, b *telegram.Bot, update *models.Update) {
		if update.Message == nil || update.Message.Text == "" {
			return
		}
		if !shouldRespond(update, botID, botUsername) {
			return
		}

		chatID := update.Message.Chat.ID
		userQuery := update.Message.Text

		var wg sync.WaitGroup
		typingCtx, cancelTyping := context.WithCancel(ctx)
		wg.Add(1)
		go func() {
			defer wg.Done()
			ticker := time.NewTicker(4 * time.Second)
			defer ticker.Stop()
			b.SendChatAction(ctx, &telegram.SendChatActionParams{ChatID: chatID, Action: models.ChatActionTyping})
			for {
				select {
				case <-ticker.C:
					b.SendChatAction(ctx, &telegram.SendChatActionParams{ChatID: chatID, Action: models.ChatActionTyping})
				case <-typingCtx.Done():
					return
				}
			}
		}()

		sessionsMutex.Lock()
		session, exists := userSessions[chatID]
		if !exists {
			log.Printf("Initializing new chat session for ChatID: %d", chatID)
			llm, err := ollama.New(ollama.WithModel(ragCore.LLMModel), ollama.WithServerURL(ragCore.LLMBaseURL))
			if err != nil {
				log.Println("Error creating LLM:", err)
				cancelTyping()
				sessionsMutex.Unlock()
				return
			}

			condensePrompt := prompts.NewPromptTemplate(
				multilingualCondenseTemplate,
				[]string{"chat_history", "query"},
			)
			condenseChain := chains.NewLLMChain(llm, condensePrompt)

			qaPrompt := prompts.NewPromptTemplate(
				multilingualQATemplate,
				[]string{"context", "query", "original_input"},
			)
			qaChain := chains.NewLLMChain(llm, qaPrompt)

			retriever := vectorstores.ToRetriever(ragCore.VectorStore, 6)

			session = &UserSession{
				CondenseChain: condenseChain,
				QAChain:       qaChain,
				Retriever:     retriever,
				History:       "",
			}
			userSessions[chatID] = session
		}
		sessionsMutex.Unlock()

		searchQuery := userQuery

		if session.History != "" {
			res, err := chains.Call(ctx, session.CondenseChain, map[string]any{
				"query":        userQuery,
				"chat_history": session.History,
			})
			if err == nil {
				if condensed, ok := res["text"].(string); ok {
					searchQuery = condensed
				}
			}
		}

		docs, err := session.Retriever.GetRelevantDocuments(ctx, searchQuery)
		if err != nil {
			log.Printf("Error retrieving documents: %v", err)
			b.SendMessage(ctx, &telegram.SendMessageParams{ChatID: chatID, Text: "Error searching documents."})
			cancelTyping()
			wg.Wait()
			return
		}

		contextText := ""
		for _, doc := range docs {
			contextText += doc.PageContent + "\n\n"
		}

		qaRes, err := chains.Call(ctx, session.QAChain, map[string]any{
			"context":        contextText,
			"query":          searchQuery,
			"original_input": userQuery,
		})

		cancelTyping()
		wg.Wait()

		if err != nil {
			log.Printf("Error running QA chain: %v", err)
			b.SendMessage(ctx, &telegram.SendMessageParams{ChatID: chatID, Text: "Error processing request."})
			return
		}

		answer, _ := qaRes["text"].(string)
		session.History += fmt.Sprintf("\nHuman: %s\nAI: %s", userQuery, answer)

		// Format Sources
		sourceText := formatUniqueSources(docs)

		finalResponse := escapeMarkdown(answer) + sourceText
		_, err = b.SendMessage(ctx, &telegram.SendMessageParams{
			ChatID:    chatID,
			Text:      finalResponse,
			ParseMode: models.ParseModeMarkdown,
		})

		if err != nil {
			log.Println("Markdown failed, sending plain text:", err)
			b.SendMessage(ctx, &telegram.SendMessageParams{
				ChatID: chatID,
				Text:   answer + "\n(Sources hidden due to formatting error)",
			})
		}
	}
}

func startChatSession(ctx context.Context, ragCore RAGCore) {
	llm, _ := ollama.New(ollama.WithModel(ragCore.LLMModel), ollama.WithServerURL(ragCore.LLMBaseURL))

	condensePrompt := prompts.NewPromptTemplate(multilingualCondenseTemplate, []string{"chat_history", "query"})
	condenseChain := chains.NewLLMChain(llm, condensePrompt)

	qaPrompt := prompts.NewPromptTemplate(multilingualQATemplate, []string{"context", "query", "original_input"})
	qaChain := chains.NewLLMChain(llm, qaPrompt)

	retriever := vectorstores.ToRetriever(ragCore.VectorStore, 4)

	history := ""
	reader := bufio.NewReader(os.Stdin)
	fmt.Println("Enter 'quit' to exit.")

	for {
		fmt.Print("\n🧑 You: ")
		input, _ := reader.ReadString('\n')
		input = strings.TrimSpace(input)
		if input == "quit" || input == "" {
			break
		}

		searchQuery := input

		// Condense
		if history != "" {
			res, err := chains.Call(ctx, condenseChain, map[string]any{
				"query":        input,
				"chat_history": history,
			})
			if err == nil {
				if val, ok := res["text"].(string); ok {
					searchQuery = val
				}
			}
		}

		// Retrieve
		docs, err := retriever.GetRelevantDocuments(ctx, searchQuery)
		if err != nil {
			log.Println("Error retrieving docs:", err)
			continue
		}

		contextText := ""
		for _, doc := range docs {
			contextText += doc.PageContent + "\n\n"
		}

		qaRes, err := chains.Call(ctx, qaChain, map[string]any{
			"context":        contextText,
			"query":          searchQuery,
			"original_input": input,
		})

		if err != nil {
			log.Println("Error:", err)
			continue
		}

		answer := qaRes["text"].(string)
		history += fmt.Sprintf("\nHuman: %s\nAI: %s", input, answer)

		fmt.Println("🤖 Bot:", answer)

		formatted := formatUniqueSources(docs)
		cleanFormatted := strings.ReplaceAll(formatted, "\\", "")
		fmt.Println(cleanFormatted)
	}
}

func formatUniqueSources(docs []schema.Document) string {
	if len(docs) == 0 {
		return ""
	}
	uniqueMap := make(map[string]bool)
	var filenames []string
	for _, doc := range docs {
		src, ok := doc.Metadata["source"].(string)
		if !ok {
			continue
		}
		_, filename := filepath.Split(src)
		if !uniqueMap[filename] {
			uniqueMap[filename] = true
			filenames = append(filenames, filename)
		}
	}
	sort.Strings(filenames)
	if len(filenames) == 0 {
		return ""
	}
	result := "\n\n📚 *Sources:*\n"
	for i, file := range filenames {
		result += fmt.Sprintf("%d\\. `%s`\n", i+1, escapeMarkdown(file))
	}
	return result
}

func loadAndSplitDocuments(dirPath string) []schema.Document {
	absolutePath, err := filepath.Abs(dirPath)
	if err != nil {
		log.Fatalf("Failed to resolve path: %v", err)
	}
	loader := documentloaders.NewRecursiveDirLoader(
		documentloaders.WithRoot(absolutePath),
		documentloaders.WithAllowExts(".txt", ".pdf", ".md", "csv"),
	)
	docs, err := loader.Load(context.Background())
	if err != nil {
		log.Fatalf("Failed to load docs: %v", err)
	}
	if len(docs) == 0 {
		log.Fatalf("No documents found in %s", absolutePath)
	}
	splitter := textsplitter.NewRecursiveCharacter(
		textsplitter.WithChunkSize(1000),
		textsplitter.WithChunkOverlap(200),
	)
	splits, err := textsplitter.SplitDocuments(splitter, docs)
	if err != nil {
		log.Fatalf("Failed to split: %v", err)
	}
	fmt.Printf("Loaded %d documents, created %d chunks.\n", len(docs), len(splits))
	return splits
}

func setupVectorStore(ctx context.Context, splits []schema.Document, baseURL, model string) (vectorstores.VectorStore, error) {
	embedderClient, err := ollama.New(ollama.WithModel(model), ollama.WithServerURL(baseURL))
	if err != nil {
		return nil, err
	}
	embedder, err := embeddings.NewEmbedder(embedderClient)
	if err != nil {
		return nil, err
	}
	milvusAddress := os.Getenv("MILVUS_ADDRESS")
	if milvusAddress == "" {
		milvusAddress = "localhost:19530"
	}
	milvusCollection := os.Getenv("MILVUS_COLLECTION")
	if milvusCollection == "" {
		milvusCollection = "chatdoc"
	}
	milvusConfig := client.Config{Address: milvusAddress}
	index, _ := entity.NewIndexAUTOINDEX(entity.COSINE)
	store, err := milvus.New(
		ctx,
		milvusConfig,
		milvus.WithEmbedder(embedder),
		milvus.WithCollectionName(milvusCollection),
		milvus.WithDropOld(),
		milvus.WithMetricType(entity.COSINE),
		milvus.WithConsistencyLevel(entity.ClStrong),
		milvus.WithIndex(index),
	)
	if err != nil {
		return nil, err
	}
	_, err = store.AddDocuments(ctx, splits)
	return store, err
}

func shouldRespond(update *models.Update, botID int64, botUsername string) bool {
	if update.Message.Chat.Type == models.ChatTypePrivate {
		return true
	}
	if update.Message.ReplyToMessage != nil && update.Message.ReplyToMessage.From != nil {
		if update.Message.ReplyToMessage.From.ID == botID {
			return true
		}
	}
	for _, ent := range update.Message.Entities {
		if ent.Type == models.MessageEntityTypeTextMention && ent.User != nil && ent.User.ID == botID {
			return true
		}
		if ent.Type == models.MessageEntityTypeMention {
			offset := int(ent.Offset)
			length := int(ent.Length)
			if offset+length <= len(update.Message.Text) {
				mention := update.Message.Text[offset : offset+length]
				if strings.EqualFold(mention, "@"+botUsername) {
					return true
				}
			}
		}
	}
	return false
}

func escapeMarkdown(text string) string {
	special := []string{"_", "*", "[", "]", "(", ")", "~", "`", ">", "#", "+", "-", "=", "|", "{", "}", ".", "!"}
	for _, char := range special {
		text = strings.ReplaceAll(text, char, "\\"+char)
	}
	return text
}

func checkDirectory(dirPath string) {
	if _, err := os.Stat(dirPath); os.IsNotExist(err) {
		log.Fatalf("Directory '%s' does not exist.", dirPath)
	}
}
