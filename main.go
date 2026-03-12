package main

import (
    "bytes"
    "context"
    "encoding/json"
    "fmt"
    "io"
    "log"
    "net/http"
    "strconv"
    "strings"

    "github.com/firebase/genkit/go/genkit"
    "github.com/firebase/genkit/go/plugins/googlegenai"
    "github.com/firebase/genkit/go/plugins/server"
    "github.com/joho/godotenv"
)

// Define input schema
type QuestionIntent struct {
    Question string `json:"question" jsonschema:"description=The question to be answered"`
}

// Context unmarshals from either a JSON number or a JSON string (e.g. model returns "4" for servings).
type Context string

func (n *Context) UnmarshalJSON(data []byte) error {
	var i int
	if err := json.Unmarshal(data, &i); err == nil {
		*n = Context(i)
		return nil
	}
	var s string
	if err := json.Unmarshal(data, &s); err != nil {
		return err
	}
	i, err := strconv.Atoi(strings.TrimSpace(s))
	if err != nil {
		return err
	}
	*n = Context(i)
	return nil
}

// Define output schema
type QuestionSubject struct {
    Subject  string   `json:"subject"`
    Context  string   `json:"context"`
}

// wrapBodyForGenkit ensures the request body has a top-level "data" key so Genkit's
// handler receives the flow input. Accepts both {"data": {...}} and raw {...}.
func wrapBodyForGenkit(next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Body == nil || r.ContentLength == 0 {
			next.ServeHTTP(w, r)
			return
		}
		raw, err := io.ReadAll(r.Body)
		r.Body.Close()
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		var parsed map[string]json.RawMessage
		if err := json.Unmarshal(raw, &parsed); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		if _, hasData := parsed["data"]; hasData {
			r.Body = io.NopCloser(bytes.NewReader(raw))
		} else {
			wrapped, _ := json.Marshal(map[string]json.RawMessage{"data": raw})
			r.Body = io.NopCloser(bytes.NewReader(wrapped))
			r.ContentLength = int64(len(wrapped))
		}
		next.ServeHTTP(w, r)
	}
}

func main() {
    // Load .env so GEMINI_API_KEY is set when run via genkit start
    _ = godotenv.Load()

    ctx := context.Background()

    // Initialize Genkit with the Google AI plugin and load prompts from ./prompts
    g := genkit.Init(ctx,
        genkit.WithPlugins(&googlegenai.GoogleAI{}),
        genkit.WithDefaultModel("googleai/gemini-2.5-flash"),
        genkit.WithPromptDir("./prompts"),
    )

    // Register schemas so .prompt files can reference them by name (see genkit.dev/docs/go/dotprompt)
    genkit.DefineSchemaFor[QuestionIntent](g)
    genkit.DefineSchemaFor[QuestionSubject](g)

    // Define a recipe generator flow
    questionSubjectFlow := genkit.DefineFlow(g, "questionSubjectFlow", func(ctx context.Context, input *QuestionIntent) (*QuestionSubject, error) {
        // Look up .prompt file with type information (see genkit.dev/docs/go/dotprompt)
        questionSubjectPrompt := genkit.LookupDataPrompt[QuestionIntent, *QuestionSubject](g, "question_subject")
        if questionSubjectPrompt == nil {
            return nil, fmt.Errorf("prompt question_subject not found")
        }

        // Execute with strongly-typed input, get strongly-typed output
        questionSubject, _, err := questionSubjectPrompt.Execute(ctx, QuestionIntent{Question: input.Question})
        if err != nil {
            return nil, err
        }
        return questionSubject, nil
    })

    // Run the flow once to test it
    questionSubject, err := questionSubjectFlow.Run(ctx, &QuestionIntent{
        Question: "Whats with the oil crisis?",
    })
    if err != nil {
        log.Fatalf("could not generate question subject: %v", err)
    }
    fmt.Println(questionSubject)
    fmt.Println(questionSubject.Subject)
    fmt.Println(questionSubject.Context)

    // Start a server to serve the flow and keep the app running for the Developer UI
    mux := http.NewServeMux()
    flowHandler := genkit.Handler(questionSubjectFlow)
    mux.HandleFunc("POST /question", wrapBodyForGenkit(flowHandler))

    log.Println("Starting server on http://localhost:3400")
    log.Println("Flow available at: POST http://localhost:3400/question")
    log.Fatal(server.Start(ctx, "127.0.0.1:3400", mux))
}