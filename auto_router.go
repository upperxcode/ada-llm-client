// Package llmclient provides an auto-routing client that checks
// static responses before calling the LLM.
package llmclient

import (
	"context"
)

// AutoRouterClient wraps an LLMClient and automatically checks static
// responses before delegating to the underlying client. This saves
// tokens and improves response time for common inputs.
type AutoRouterClient struct {
	client LLMClient
}

// NewAutoRouterClient creates a new client that automatically routes
// common inputs to static responses before calling the LLM.
func NewAutoRouterClient(client LLMClient) *AutoRouterClient {
	return &AutoRouterClient{client: client}
}

// Generate sends an inference request, automatically checking for
// static responses first. If a static match is found, returns it
// immediately without calling the underlying LLM.
func (arc *AutoRouterClient) Generate(ctx context.Context, req InferenceRequest) (string, error) {
	// Check for static response first
	if response, ok := CheckStaticResponse(req.UserPrompt); ok {
		return response, nil
	}

	// Fall back to LLM
	return arc.client.Generate(ctx, req)
}

// GenerateStream sends a streaming inference request, automatically
// checking for static responses first.
func (arc *AutoRouterClient) GenerateStream(ctx context.Context, req InferenceRequest, onChunk func(string)) (string, error) {
	// Check for static response first
	if response, ok := CheckStaticResponse(req.UserPrompt); ok {
		// Call the chunk callback once with the full response
		if onChunk != nil {
			onChunk(response)
		}
		return response, nil
	}

	// Fall back to streaming LLM
	return arc.client.(StreamingLLMClient).GenerateStream(ctx, req, onChunk)
}

// WrapClient wraps any LLMClient to automatically use static responses.
// This is a convenience function for quick setup.
func WrapClient(client LLMClient) *AutoRouterClient {
	return NewAutoRouterClient(client)
}

// EnableStaticRouting sets a global flag to enable automatic static routing
// in all newly created clients. Default is false.
var enableStaticRouting bool

// SetStaticRoutingEnabled enables or disables automatic static routing.
func SetStaticRoutingEnabled(enabled bool) {
	enableStaticRouting = enabled
}

// IsStaticRoutingEnabled returns whether automatic static routing is enabled.
func IsStaticRoutingEnabled() bool {
	return enableStaticRouting
}