package llmclient

import (
	"context"
	"testing"
)

func TestAutoRouterClient_Generate_StaticResponse(t *testing.T) {
	// Create a mock LLM client that should never be called for static inputs
	mockCalled := false
	mockClient := &mockClient{
		generateFunc: func(ctx context.Context, req InferenceRequest) (string, error) {
			mockCalled = true
			return "LLM response", nil
		},
	}

	autoClient := NewAutoRouterClient(mockClient)

	// "hello" should match static response
	resp, err := autoClient.Generate(context.Background(), InferenceRequest{
		UserPrompt: "hello",
	})

	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if mockCalled {
		t.Error("LLM client should not have been called for static input")
	}
	if resp == "" {
		t.Error("expected non-empty response")
	}
}

func TestAutoRouterClient_Generate_LLMResponse(t *testing.T) {
	mockClient := &mockClient{
		generateFunc: func(ctx context.Context, req InferenceRequest) (string, error) {
			return "LLM response", nil
		},
	}

	autoClient := NewAutoRouterClient(mockClient)

	// "random question" should not match static response
	resp, err := autoClient.Generate(context.Background(), InferenceRequest{
		UserPrompt: "random question that doesn't match",
	})

	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if resp != "LLM response" {
		t.Errorf("expected 'LLM response', got %q", resp)
	}
}

func TestAutoRouterClient_GenerateStream_StaticResponse(t *testing.T) {
	mockClient := &mockClient{
		generateFunc: func(ctx context.Context, req InferenceRequest) (string, error) {
			return "LLM response", nil
		},
	}

	autoClient := NewAutoRouterClient(mockClient)

	var chunks []string
	resp, err := autoClient.GenerateStream(context.Background(), InferenceRequest{
		UserPrompt: "hello",
	}, func(accumulated string) {
		chunks = append(chunks, accumulated)
	})

	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(chunks) != 1 {
		t.Errorf("expected 1 chunk, got %d", len(chunks))
	}
	if resp == "" {
		t.Error("expected non-empty response")
	}
}

func TestWrapClient(t *testing.T) {
	mockClient := &mockClient{
		generateFunc: func(ctx context.Context, req InferenceRequest) (string, error) {
			return "LLM response", nil
		},
	}

	wrapped := WrapClient(mockClient)
	if wrapped == nil {
		t.Fatal("expected non-nil wrapped client")
	}

	// Test static response
	resp, err := wrapped.Generate(context.Background(), InferenceRequest{
		UserPrompt: "hello",
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if resp == "" {
		t.Error("expected non-empty response")
	}
}

func TestStaticRoutingEnabled(t *testing.T) {
	// Test default state
	SetStaticRoutingEnabled(false)
	if IsStaticRoutingEnabled() {
		t.Error("expected static routing to be disabled by default")
	}

	// Enable
	SetStaticRoutingEnabled(true)
	if !IsStaticRoutingEnabled() {
		t.Error("expected static routing to be enabled")
	}

	// Disable
	SetStaticRoutingEnabled(false)
	if IsStaticRoutingEnabled() {
		t.Error("expected static routing to be disabled")
	}
}

// Ensure AutoRouterClient implements LLMClient
func TestAutoRouterClient_Interface(t *testing.T) {
	var _ LLMClient = (*AutoRouterClient)(nil)
}