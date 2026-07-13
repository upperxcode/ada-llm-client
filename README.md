# ada-llm-client

A minimal, isolated Go package for communicating with Large Language Model (LLM) providers via HTTP. This module provides a clean, interface-driven abstraction for OpenAI-compatible APIs.

## Purpose

This package is designed to be **completely decoupled** from databases, frontends, and orchestrator logic. It handles only:
- Sending prompts to LLM providers
- Receiving and parsing responses
- Context-aware cancellation and timeouts

## Features

- **Minimal Dependencies**: Uses only Go's standard library (`net/http`, `encoding/json`, `context`)
- **OpenAI-Compatible**: Works with Ollama, DeepSeek, Qwen, OpenRouter, and any OpenAI-compatible API
- **Context Support**: Honors cancellation and timeout via `context.Context`
- **Testable**: Interface-based design allows easy mocking for unit tests
- **Streaming Support**: Real-time response streaming via callbacks

## Installation

```bash
go get ada-llm-client
```

## Usage

### Basic Example

```go
package main

import (
    "context"
    "fmt"
    "time"

    "ada-llm-client"
)

func main() {
    // Check static responses first (saves tokens!)
    if response, ok := llmclient.CheckStaticResponse("hello"); ok {
        fmt.Println(response)
        return
    }

    // Create a client (provider-agnostic)
    client := llmclient.NewOpenAIClient("http://localhost:11434/v1", "")

    // Prepare the inference request
    req := llmclient.InferenceRequest{
        SystemPrompt: "You are a helpful Go specialist.",
        UserPrompt:   "Explain context cancellation in Go.",
        Config: llmclient.InferenceConfig{
            Model:       "llama2",
            Temperature: 0.7,
            MaxTokens:   500,
            TopP:        0.9,
        },
    }

    // Generate with context (supports timeout/cancellation)
    ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
    defer cancel()

    response, err := client.Generate(ctx, req)
    if err != nil {
        panic(err)
    }

    fmt.Println(response)
}
```

### With API Key (OpenRouter, etc.)

```go
client := llmclient.NewOpenAIClient(
    "https://openrouter.ai/api/v1",
    "your-api-key-here",
)

// Or with ConnectionConfig
client := llmclient.NewClient(llmclient.ConnectionConfig{
    Type:    llmclient.ConnectionTypeOpenAI,
    BaseURL: "https://openrouter.ai/api/v1",
    APIKey:  "your-api-key-here",
    Model:   "gpt-4",
})
```

### Health Check Example

```go
client := llmclient.NewOpenAIClient("https://openrouter.ai/api/v1", "api-key")
healthChecker := client.(llmclient.HealthChecker)

// Test connection
result := healthChecker.TestConnection(ctx, "openai", "api-key", "https://openrouter.ai/api/v1")
fmt.Printf("Connection OK: %v, Latency: %dms\n", result.ConnectionOK, result.LatencyMs)

// Test specific model
modelResult := healthChecker.TestModel(ctx, "openai", "api-key", "https://openrouter.ai/api/v1", "gpt-4")
fmt.Printf("Model OK: %v, Error: %s\n", modelResult.ModelExists, modelResult.Error)
```

### With API Key (OpenRouter, etc.)

```go
client := llmclient.NewOpenAIClient(
    "https://openrouter.ai/api/v1",
    "your-api-key-here",
)

// Or with ConnectionConfig
client := llmclient.NewClient(llmclient.ConnectionConfig{
    Type:    llmclient.ConnectionTypeOpenAI,
    BaseURL: "https://openrouter.ai/api/v1",
    APIKey:  "your-api-key-here",
    Model:   "gpt-4",
})
```

### Streaming Example

```go
client := llmclient.NewOpenAIClient("https://openrouter.ai/api/v1", "api-key")

req := llmclient.InferenceRequest{
    SystemPrompt: "You are a helpful assistant.",
    UserPrompt:   "Write a long explanation...",
    Config: llmclient.InferenceConfig{
        Model: "gpt-4",
    },
}

// Streaming in real-time
resp, err := client.GenerateStream(ctx, req, func(accumulated string) {
    // Called with each text chunk
    fmt.Print(accumulated)
})
```

### Mocking for Unit Tests

```go
// Create a mock implementation for testing
type mockClient struct {
    generateFunc func(ctx context.Context, req llmclient.InferenceRequest) (string, error)
}

func (m *mockClient) Generate(ctx context.Context, req llmclient.InferenceRequest) (string, error) {
    if m.generateFunc != nil {
        return m.generateFunc(ctx, req)
    }
    return "mock response", nil
}

// Use in tests
func TestSomething(t *testing.T) {
    mock := &mockClient{
        generateFunc: func(ctx context.Context, req llmclient.InferenceRequest) (string, error) {
            return "deterministic test response", nil
        },
    }

    // Use mock in your test
    result, err := mock.Generate(ctx, req)
    // ...
}
```

## API Reference

### Types

#### `ConnectionType`

Defines the type of LLM provider connection.

```go
type ConnectionType string

const (
    ConnectionTypeOpenAI    ConnectionType = "openai"
    ConnectionTypeAnthropic ConnectionType = "anthropic"
    ConnectionTypeGemini    ConnectionType = "gemini"
    ConnectionTypeUnknown   ConnectionType = "unknown"
)
```

#### `ConnectionConfig`

Provider-agnostic configuration for connecting to an LLM provider.

```go
type ConnectionConfig struct {
    Type    ConnectionType `json:"type"`     // Provider type
    BaseURL string         `json:"base_url"` // API endpoint
    APIKey  string         `json:"api_key"`  // Optional API key
    Model   string         `json:"model"`    // Default model
    Proxy   string         `json:"proxy"`    // Optional proxy
    Timeout int            `json:"timeout"`  // Timeout in seconds
}
```

#### `InferenceConfig`

Configuration parameters for an LLM inference request.

```go
type InferenceConfig struct {
    Model       string  `json:"model"`
    Temperature float64 `json:"temperature"`
    MaxTokens   int     `json:"max_tokens"`
    TopP        float64 `json:"top_p"`
}
```

#### `InferenceRequest`

Complete request structure.

```go
type InferenceRequest struct {
    SystemPrompt string          `json:"system_prompt"`
    UserPrompt   string          `json:"user_prompt"`
    Config       InferenceConfig `json:"config"`
}
```

#### `LLMClient` Interface

```go
type LLMClient interface {
    Generate(ctx context.Context, req InferenceRequest) (string, error)
}
```

#### `StreamingLLMClient` Interface

```go
type StreamingLLMClient interface {
    LLMClient
    GenerateStream(ctx context.Context, req InferenceRequest, onChunk func(accumulated string)) (string, error)
}
```

#### `HealthChecker` Interface

```go
type HealthChecker interface {
    TestConnection(ctx context.Context, provider, apiKey, baseURL string) HealthCheckResult
    TestModel(ctx context.Context, provider, apiKey, baseURL, model string) HealthCheckResult
}
```

#### `HealthCheckResult`

Detailed health check information.

```go
type HealthCheckResult struct {
    Success       bool   `json:"success"`
    Provider      string `json:"provider,omitempty"`
    Model         string `json:"model,omitempty"`
    ConnectionOK  bool   `json:"connection_ok"`
    ModelExists   bool   `json:"model_exists"`
    HasAPIKey     bool   `json:"has_api_key"`
    MaxTokens     int    `json:"max_tokens,omitempty"`
    Error         string `json:"error,omitempty"`
    ErrorType     string `json:"error_type,omitempty"` // "auth", "network", "model", "rate_limit"
    LatencyMs     int    `json:"latency_ms,omitempty"`
    ModelInfo     string `json:"model_info,omitempty"`
    RateLimit     bool   `json:"rate_limited,omitempty"`
    IsStreaming   bool   `json:"streaming_supported,omitempty"`
}
```

### Functions

#### `NewClient(cfg ConnectionConfig) LLMClient`

Creates a new LLM client based on the connection configuration. Routes to the appropriate implementation internally.

#### `NewStreamingClient(cfg ConnectionConfig) StreamingLLMClient`

Creates a new streaming-capable LLM client.

#### `NewOpenAIClient(baseURL, apiKey string) *OpenAIClient`

Creates a new OpenAI-compatible LLM client.

- `baseURL`: The API endpoint (e.g., `http://localhost:11434/v1` for Ollama)
- `apiKey`: Optional API key (required for OpenRouter, DeepSeek, etc.)

#### `NewOpenAIClientWithModel(baseURL, apiKey, model string) *OpenAIClient`

Creates a new OpenAI-compatible client with a default model.

## Architecture

The package follows clean architecture principles:

```
ada-llm-client/
├── go.mod               # Module definition
├── client.go            # Interface and factory
├── open_ai_client.go    # OpenAI-compatible implementation
└── client_test.go       # Unit and integration tests
```

## Testing

### Quick Commands

```bash
# Run all tests
go test -v -race ./...

# Run with coverage
go test -cover ./...
```

### Development Script

A helper script is available at `scripts/run`:

```bash
# Show help
./scripts/run help

# Build the module
./scripts/run build

# Build standalone binary
./scripts/run build-bin

# Run tests
./scripts/run test

# Run tests with race detector
./scripts/run test-race
```

## Standalone Server (via curl)

### Quick Start

```bash
# Start server with default Ollama (no API key)
./scripts/start-server

# Start server with OpenRouter and API key
ADA_LLM_API_KEY="your-key" ./scripts/start-server "" https://openrouter.ai/api/v1 "your-key"
```

### Test with curl

```bash
# Test with custom question
./scripts/test-curl "qual as 5 capitais mais importantes do Brasil?"

# Interactive mode
./scripts/test-curl -i

# Custom configuration
ADA_LLM_API_KEY="your-key" ./scripts/test-curl -u https://openrouter.ai/api/v1 "Tell me a joke"
```

## Project Structure

```
ada-llm-client/
├── .gitignore           # Git ignore file
├── AGENT.md             # Agent development guidelines
├── bin/ada-llm-server   # Built binary
├── client.go            # LLMClient interface definition
├── client_test.go       # Unit tests
├── cmd/main.go          # Standalone server entry point
├── go.mod               # Go module definition
├── open_ai_client.go    # OpenAI-compatible implementation
├── README.md            # This file
└── scripts/
    ├── run              # Development helper script
    ├── menu             # Interactive dashboard
    ├── start-server     # Start standalone server
    └── test-curl        # Test via curl
```

## License

MIT
## Static Response Router (Token Saver)

To save LLM tokens and improve performance, the package includes a static response router for common greetings and questions:

### Usage

```go
// Check for static response before calling LLM
if response, ok := llmclient.CheckStaticResponse(userInput); ok {
    // Return static response immediately - no LLM call needed!
    return response
}

// Only call LLM for complex queries
client := llmclient.NewOpenAIClient(baseURL, apiKey)
resp, err := client.Generate(ctx, req)
```

### Supported Responses

The `responses.json` file includes responses in multiple languages:

| Input | Response |
|-------|----------|
| "hello", "hi" | English greeting |
| "oi", "olá" | Portuguese greeting |
| "who are you" | English intro |
| "quem é você" | Portuguese intro |
| "help", "ajuda" | Help message |
| "status", "/status" | System status |

### Custom Responses

```go
// Create a custom router
router, _ := llmclient.NewStaticRouterFromJSON(customJSON)

// Or add responses at runtime
router.AddResponse("custom command", "Custom response")
```

### Benefits

1. **0ms latency** for common inputs
2. **Zero token consumption** for greetings
3. **Clean chat history** (no "hello" noise)
4. **Easy customization** via JSON file
