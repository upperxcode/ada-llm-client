// Package main provides a standalone HTTP server for testing the ada-llm-client.
// Usage:
//
//	# With Ollama (no API key)
//	./cmd/main --port=8080 --url=http://localhost:11434/v1
//
//	# With OpenRouter (with API key)
//	./cmd/main --port=8080 --url=https://openrouter.ai/api/v1 --key=your-api-key
//
// Test with curl:
//
//	curl -X POST http://localhost:8080/generate \
//	  -H "Content-Type: application/json" \
//	  -d '{"system_prompt": "You are a helpful assistant.", "user_prompt": "Hello", "model": "llama2", "temperature": 0.7}'
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	llmclient "ada-llm-client"
)

// Request represents a generation request from curl
type Request struct {
	SystemPrompt string  `json:"system_prompt"`
	UserPrompt   string  `json:"user_prompt"`
	Model        string  `json:"model"`
	Temperature  float64 `json:"temperature"`
	MaxTokens    int     `json:"max_tokens"`
	TopP         float64 `json:"top_p"`
	Timeout      int     `json:"timeout"` // seconds, 0 = no timeout
}

// Response represents the generation response
type Response struct {
	Success bool   `json:"success"`
	Content string `json:"content"`
	Error   string `json:"error,omitempty"`
}

func main() {
	port := flag.String("port", "8080", "HTTP server port")
	url := flag.String("url", "http://localhost:11434/v1", "LLM provider API base URL")
	key := flag.String("key", "", "API key (optional for local providers)")
	flag.Parse()

	client := llmclient.NewOpenAIClient(*url, *key)

	mux := http.NewServeMux()
	mux.HandleFunc("/generate", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
			return
		}

		body, err := io.ReadAll(r.Body)
		if err != nil {
			respondJSON(w, Response{Success: false, Error: "Failed to read request body"})
			return
		}

		var req Request
		if err := json.Unmarshal(body, &req); err != nil {
			respondJSON(w, Response{Success: false, Error: "Invalid JSON: " + err.Error()})
			return
		}

		// Create context with optional timeout
		ctx := context.Background()
		if req.Timeout > 0 {
			var cancel context.CancelFunc
			ctx, cancel = context.WithTimeout(ctx, time.Duration(req.Timeout)*time.Second)
			defer cancel()
		}

		// Build the inference request
		inferenceReq := llmclient.InferenceRequest{
			SystemPrompt: req.SystemPrompt,
			UserPrompt:   req.UserPrompt,
			Config: llmclient.InferenceConfig{
				Model:       req.Model,
				Temperature: req.Temperature,
				MaxTokens:   req.MaxTokens,
				TopP:        req.TopP,
			},
		}

		// Generate response
		content, err := client.Generate(ctx, inferenceReq)
		if err != nil {
			respondJSON(w, Response{Success: false, Error: err.Error()})
			return
		}

		respondJSON(w, Response{Success: true, Content: content})
	})

	mux.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) {
		respondJSON(w, map[string]string{"status": "ok", "provider": *url})
	})

	mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprintf(w, `ada-llm-client Standalone Server

Usage:
  curl -X POST http://localhost:%s/generate \\
    -H "Content-Type: application/json" \\
    -d '{"system_prompt": "...", "user_prompt": "...", "model": "..."}'

Endpoints:
  POST /generate - Generate text from LLM
  GET  /health    - Health check

Configured provider: %s
`, *port, *url)
	})

	server := &http.Server{
		Addr:    ":" + *port,
		Handler: mux,
	}

	// Handle graceful shutdown
	go func() {
		sigChan := make(chan os.Signal, 1)
		signal.Notify(sigChan, syscall.SIGINT, syscall.SIGTERM)
		<-sigChan
		log.Println("Shutting down server...")
		server.Shutdown(context.Background())
	}()

	log.Printf("Server starting on port %s (provider: %s)", *port, *url)
	if *key != "" {
		log.Println("API key configured")
	}

	if err := server.ListenAndServe(); err != http.ErrServerClosed {
		log.Fatalf("Server error: %v", err)
	}
}

func respondJSON(w http.ResponseWriter, data any) {
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(data)
}
