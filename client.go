// Package llmclient provides a simple, modular interface for communicating with
// Large Language Model (LLM) providers via HTTP. It supports OpenAI-compatible APIs
// such as Ollama, DeepSeek, Qwen, and OpenRouter.
package llmclient

import (
	"context"
	"net/http"
)

// ConnectionType defines the type of LLM provider connection.
type ConnectionType string

const (
	// ConnectionTypeOpenAI indicates an OpenAI-compatible API endpoint
	ConnectionTypeOpenAI ConnectionType = "openai"
	// ConnectionTypeAnthropic indicates an Anthropic API endpoint
	ConnectionTypeAnthropic ConnectionType = "anthropic"
	// ConnectionTypeGemini indicates a Google Gemini API endpoint
	ConnectionTypeGemini ConnectionType = "gemini"
	// ConnectionTypeUnknown indicates an unknown provider type
	ConnectionTypeUnknown ConnectionType = "unknown"
)

// ConnectionConfig holds the configuration for connecting to an LLM provider.
// It is provider-agnostic and the system internally routes to the correct
// implementation based on the Type field.
type ConnectionConfig struct {
	Type     ConnectionType `json:"type"`     // Provider type (openai, anthropic, gemini, etc.)
	BaseURL  string         `json:"base_url"` // API endpoint (e.g., http://localhost:11434/v1)
	APIKey   string         `json:"api_key"`  // Optional API key
	Model    string         `json:"model"`    // Default model to use
	Proxy    string         `json:"proxy"`    // Optional proxy URL
	Timeout  int            `json:"timeout"`  // Request timeout in seconds (0 = default)
}

// InferenceConfig holds the configuration parameters for an LLM inference request.
type InferenceConfig struct {
	Model       string  `json:"model"`
	Temperature float64 `json:"temperature"`
	MaxTokens   int     `json:"max_tokens"`
	TopP        float64 `json:"top_p"`
}

// InferenceRequest represents a complete request to an LLM provider.
// It encapsulates the system prompt, user prompt, and inference parameters.
type InferenceRequest struct {
	SystemPrompt string          `json:"system_prompt"`
	UserPrompt   string          `json:"user_prompt"`
	Config       InferenceConfig `json:"config"`
}

// LLMClient defines the interface for any LLM provider implementation.
// Implementations handle the HTTP communication details and return
// the raw response text from the model.
type LLMClient interface {
	// Generate sends an inference request to the LLM and returns the response.
	// The context allows for cancellation and timeout propagation.
	Generate(ctx context.Context, req InferenceRequest) (string, error)
}

// HealthCheckResult contains detailed health check information.
type HealthCheckResult struct {
	Success       bool   `json:"success"`
	Provider      string `json:"provider,omitempty"`
	Model         string `json:"model,omitempty"`
	ConnectionOK  bool   `json:"connection_ok"`
	ModelExists   bool   `json:"model_exists"`
	HasAPIKey     bool   `json:"has_api_key"`
	MaxTokens     int    `json:"max_tokens,omitempty"`
	Error         string `json:"error,omitempty"`
	ErrorType     string `json:"error_type,omitempty"` // "auth", "network", "model", "rate_limit", etc.
	LatencyMs     int    `json:"latency_ms,omitempty"`
	ModelInfo     string `json:"model_info,omitempty"` // Model description if available
	RateLimit     bool   `json:"rate_limited,omitempty"`
	IsStreaming   bool   `json:"streaming_supported,omitempty"`
}

// HealthChecker defines the interface for checking LLM provider health.
type HealthChecker interface {
	// TestConnection checks if the provider is accessible.
	TestConnection(ctx context.Context, provider, apiKey, baseURL string) HealthCheckResult

	// TestModel checks if a specific model is available and working.
	TestModel(ctx context.Context, provider, apiKey, baseURL, model string) HealthCheckResult
}

// HealthCheckClient combines LLMClient with health checking capabilities.
type HealthCheckClient interface {
	LLMClient
	HealthChecker
}

// StreamingLLMClient defines the interface for providers that support streaming
// responses. It receives text deltas as they are generated, enabling real-time
// UI updates without waiting for the complete response.
type StreamingLLMClient interface {
	LLMClient
	// GenerateStream sends an inference request and calls onChunk with each text delta.
	// The callback receives the accumulated text so far on each chunk.
	// Returns the final response when complete.
	GenerateStream(ctx context.Context, req InferenceRequest, onChunk func(accumulated string)) (string, error)
}

// NewClient creates a new LLM client based on the connection configuration.
// This is the main factory function that routes to the appropriate implementation
// based on the connection type.
func NewClient(cfg ConnectionConfig) LLMClient {
	return &OpenAIClient{
		baseURL:    cfg.BaseURL,
		apiKey:     cfg.APIKey,
		model:      cfg.Model,
		httpClient: &http.Client{},
	}
}

// NewStreamingClient creates a new streaming-capable LLM client.
// Use this when you need real-time response streaming.
func NewStreamingClient(cfg ConnectionConfig) StreamingLLMClient {
	return &OpenAIClient{
		baseURL:    cfg.BaseURL,
		apiKey:     cfg.APIKey,
		model:      cfg.Model,
		httpClient: &http.Client{},
	}
}

// NewOpenAIClient creates a new OpenAI-compatible LLM client.
// The baseURL should point to the provider's API endpoint, e.g.:
//   - Ollama: "http://localhost:11434/v1"
//   - OpenRouter: "https://openrouter.ai/api/v1"
//
// The apiKey parameter is optional and only required for providers that need authentication.
func NewOpenAIClient(baseURL, apiKey string) *OpenAIClient {
	return &OpenAIClient{
		baseURL:    baseURL,
		apiKey:     apiKey,
		httpClient: &http.Client{},
	}
}

// NewOpenAIClientWithModel creates a new OpenAI-compatible client with a default model.
func NewOpenAIClientWithModel(baseURL, apiKey, model string) *OpenAIClient {
	return &OpenAIClient{
		baseURL:    baseURL,
		apiKey:     apiKey,
		model:      model,
		httpClient: &http.Client{},
	}
}