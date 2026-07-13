package llmclient

import (
	"context"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"
)

func TestNewOpenAIClient(t *testing.T) {
	client := NewOpenAIClient("http://localhost:11434/v1", "")
	if client == nil {
		t.Fatal("expected non-nil client")
	}
	if client.baseURL != "http://localhost:11434/v1" {
		t.Errorf("expected baseURL 'http://localhost:11434/v1', got %q", client.baseURL)
	}
}

func TestNewOpenAIClientWithAPIKey(t *testing.T) {
	client := NewOpenAIClient("https://openrouter.ai/api/v1", "test-api-key")
	if client == nil {
		t.Fatal("expected non-nil client")
	}
	if client.baseURL != "https://openrouter.ai/api/v1" {
		t.Errorf("expected baseURL 'https://openrouter.ai/api/v1', got %q", client.baseURL)
	}
	if client.apiKey != "test-api-key" {
		t.Errorf("expected apiKey 'test-api-key', got %q", client.apiKey)
	}
}

func TestGenerate_Success(t *testing.T) {
	// Create a test server that mimics Ollama's OpenAI-compatible API
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/chat/completions" {
			t.Errorf("unexpected path: %s", r.URL.Path)
		}
		if r.Method != http.MethodPost {
			t.Errorf("unexpected method: %s", r.Method)
		}
		if r.Header.Get("Content-Type") != "application/json" {
			t.Errorf("missing Content-Type header")
		}

		// Return a mock response
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		w.Write([]byte(`{
			"choices": [{
				"message": {"content": "Hello, this is a test response"},
				"finish_reason": "stop"
			}]
		}`))
	}))
	defer server.Close()

	client := NewOpenAIClient(server.URL, "")

	req := InferenceRequest{
		SystemPrompt: "You are a helpful assistant.",
		UserPrompt:   "Hello",
		Config: InferenceConfig{
			Model:       "llama2",
			Temperature: 0.7,
			MaxTokens:   100,
		},
	}

	resp, err := client.Generate(context.Background(), req)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if resp != "Hello, this is a test response" {
		t.Errorf("unexpected response: %q", resp)
	}
}

func TestGenerate_WithContextCancellation(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// Simulate a slow response
		time.Sleep(2 * time.Second)
		w.WriteHeader(http.StatusOK)
	}))
	defer server.Close()

	client := NewOpenAIClient(server.URL, "")

	ctx, cancel := context.WithTimeout(context.Background(), 100*time.Millisecond)
	defer cancel()

	req := InferenceRequest{
		UserPrompt: "Hello",
		Config: InferenceConfig{
			Model: "llama2",
		},
	}

	_, err := client.Generate(ctx, req)
	if err == nil {
		t.Fatal("expected error due to context cancellation")
	}
}

func TestGenerate_APIError(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusUnauthorized)
		w.Write([]byte(`{"error": {"message": "Invalid API key"}}`))
	}))
	defer server.Close()

	client := NewOpenAIClient(server.URL, "invalid-key")

	req := InferenceRequest{
		UserPrompt: "Hello",
		Config: InferenceConfig{
			Model: "llama2",
		},
	}

	_, err := client.Generate(context.Background(), req)
	if err == nil {
		t.Fatal("expected error for 401 status")
	}
}

func TestGenerate_NoChoices(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		w.Write([]byte(`{}`))
	}))
	defer server.Close()

	client := NewOpenAIClient(server.URL, "")

	req := InferenceRequest{
		UserPrompt: "Hello",
		Config: InferenceConfig{
			Model: "llama2",
		},
	}

	_, err := client.Generate(context.Background(), req)
	if err == nil {
		t.Fatal("expected error for empty choices")
	}
}

func TestGenerate_WithAPIKey(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		auth := r.Header.Get("Authorization")
		if auth != "Bearer test-token" {
			t.Errorf("expected Authorization header 'Bearer test-token', got %q", auth)
		}
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		w.Write([]byte(`{
			"choices": [{
				"message": {"content": "OK"},
				"finish_reason": "stop"
			}]
		}`))
	}))
	defer server.Close()

	client := NewOpenAIClient(server.URL, "test-token")

	req := InferenceRequest{
		UserPrompt: "Test",
		Config: InferenceConfig{
			Model: "test-model",
		},
	}

	_, err := client.Generate(context.Background(), req)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
}

func TestGenerate_EmptySystemPrompt(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		w.Write([]byte(`{
			"choices": [{
				"message": {"content": "Response without system prompt"},
				"finish_reason": "stop"
			}]
		}`))
	}))
	defer server.Close()

	client := NewOpenAIClient(server.URL, "")

	req := InferenceRequest{
		// SystemPrompt is empty
		UserPrompt: "Hello",
		Config: InferenceConfig{
			Model: "llama2",
		},
	}

	resp, err := client.Generate(context.Background(), req)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if resp != "Response without system prompt" {
		t.Errorf("unexpected response: %q", resp)
	}
}

func TestGenerate_WithTopP(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		w.Write([]byte(`{
			"choices": [{
				"message": {"content": "Response with top_p"},
				"finish_reason": "stop"
			}]
		}`))
	}))
	defer server.Close()

	client := NewOpenAIClient(server.URL, "")

	req := InferenceRequest{
		UserPrompt: "Hello",
		Config: InferenceConfig{
			Model: "llama2",
			TopP:  0.9,
		},
	}

	_, err := client.Generate(context.Background(), req)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
}

// Mock implementation for testing the interface
type mockClient struct {
	generateFunc func(ctx context.Context, req InferenceRequest) (string, error)
}

func (m *mockClient) Generate(ctx context.Context, req InferenceRequest) (string, error) {
	if m.generateFunc != nil {
		return m.generateFunc(ctx, req)
	}
	return "mock response", nil
}

func TestLLMClient_Interface(t *testing.T) {
	// Ensure mockClient implements LLMClient interface
	var _ LLMClient = (*mockClient)(nil)

	// Test with mock that returns a static response
	mock := &mockClient{
		generateFunc: func(ctx context.Context, req InferenceRequest) (string, error) {
			return "mocked: " + req.UserPrompt, nil
		},
	}

	resp, err := mock.Generate(context.Background(), InferenceRequest{
		UserPrompt: "test",
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if resp != "mocked: test" {
		t.Errorf("unexpected response: %q", resp)
	}
}

func TestLLMClient_MockForUnitTesting(t *testing.T) {
	// This demonstrates how the interface can be mocked for unit tests
	// without actually calling an LLM provider

	mockClient := &mockClient{
		generateFunc: func(ctx context.Context, req InferenceRequest) (string, error) {
			// Return a deterministic response for testing
			return "Unit test response for: " + req.UserPrompt, nil
		},
	}

	// Simulate a function that would use the client
	processWithLLM := func(client LLMClient, prompt string) (string, error) {
		return client.Generate(context.Background(), InferenceRequest{
			SystemPrompt: "You are a test assistant.",
			UserPrompt:   prompt,
			Config: InferenceConfig{
				Model:       "test-model",
				Temperature: 0.5,
			},
		})
	}

	result, err := processWithLLM(mockClient, "What is 2+2?")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	expected := "Unit test response for: What is 2+2?"
	if result != expected {
		t.Errorf("expected %q, got %q", expected, result)
	}
}

func TestStreamingLLMClient_Interface(t *testing.T) {
	// Ensure OpenAIClient implements StreamingLLMClient interface
	var _ StreamingLLMClient = (*OpenAIClient)(nil)
}

func TestGenerateStream_Success(t *testing.T) {
	// Create a test server that returns SSE stream
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/chat/completions" {
			t.Errorf("unexpected path: %s", r.URL.Path)
		}
		if r.Header.Get("Accept") != "text/event-stream" {
			t.Errorf("expected Accept header 'text/event-stream'")
		}

		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)

		// Send SSE chunks
		chunks := []string{
			"data: {\"choices\":[{\"delta\":{\"content\":\"Hello\"},\"finish_reason\":\"\"}]}\n\n",
			"data: {\"choices\":[{\"delta\":{\"content\":\" world\"},\"finish_reason\":\"\"}]}\n\n",
			"data: {\"choices\":[{\"delta\":{\"content\":\"!\"},\"finish_reason\":\"stop\"}]}\n\n",
			"data: [DONE]\n\n",
		}

		for _, chunk := range chunks {
			w.Write([]byte(chunk))
			w.(http.Flusher).Flush()
		}
	}))
	defer server.Close()

	client := NewOpenAIClient(server.URL, "")

	req := InferenceRequest{
		SystemPrompt: "You are a helpful assistant.",
		UserPrompt:   "Hello",
		Config: InferenceConfig{
			Model: "llama2",
		},
	}

	var chunks []string
	resp, err := client.GenerateStream(context.Background(), req, func(accumulated string) {
		chunks = append(chunks, accumulated)
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	// Verify we received chunks
	if len(chunks) == 0 {
		t.Error("expected at least one chunk")
	}

	// Verify final response
	if resp != "Hello world!" {
		t.Errorf("unexpected response: %q", resp)
	}
}

func TestGenerateStream_ContextCancellation(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		// Simulate a slow stream
		time.Sleep(2 * time.Second)
	}))
	defer server.Close()

	client := NewOpenAIClient(server.URL, "")

	ctx, cancel := context.WithTimeout(context.Background(), 100*time.Millisecond)
	defer cancel()

	req := InferenceRequest{
		UserPrompt: "Hello",
		Config: InferenceConfig{
			Model: "llama2",
		},
	}

	_, err := client.GenerateStream(ctx, req, func(s string) {})
	if err == nil {
		t.Fatal("expected error due to context cancellation")
	}
}

func TestTestConnection_Success(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/models" {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusOK)
			w.Write([]byte(`{
				"data": [
					{"id": "llama2", "description": "LLaMA 2 model"},
					{"id": "gpt-4", "description": "GPT-4 model"}
				]
			}`))
		}
	}))
	defer server.Close()

	client := NewOpenAIClient(server.URL, "test-key")
	result := client.TestConnection(context.Background(), "openai", "test-key", server.URL)

	if !result.ConnectionOK {
		t.Errorf("expected connection to be OK")
	}
	if !result.HasAPIKey {
		t.Errorf("expected HasAPIKey to be true")
	}
	if !result.ModelExists {
		t.Errorf("expected ModelExists to be true")
	}
	if result.Error != "" {
		t.Errorf("unexpected error: %s", result.Error)
	}
}

func TestTestConnection_AuthError(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusUnauthorized)
		w.Write([]byte(`{"error": {"message": "Invalid API key"}}`))
	}))
	defer server.Close()

	client := NewOpenAIClient(server.URL, "invalid-key")
	result := client.TestConnection(context.Background(), "openai", "invalid-key", server.URL)

	if result.ConnectionOK {
		t.Errorf("expected connection to fail")
	}
	if result.ErrorType != "auth" {
		t.Errorf("expected error type 'auth', got %q", result.ErrorType)
	}
}

func TestTestModel_Success(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		w.Write([]byte(`{
			"choices": [{
				"message": {"content": "OK"},
				"finish_reason": "stop"
			}]
		}`))
	}))
	defer server.Close()

	client := NewOpenAIClient(server.URL, "test-key")
	result := client.TestModel(context.Background(), "openai", "test-key", server.URL, "gpt-4")

	if !result.ConnectionOK {
		t.Errorf("expected connection to be OK")
	}
	if result.Error != "" {
		t.Errorf("unexpected error: %s", result.Error)
	}
}

func TestHealthCheckClient_Interface(t *testing.T) {
	// Ensure OpenAIClient implements HealthCheckClient interface
	var _ HealthCheckClient = (*OpenAIClient)(nil)
}
