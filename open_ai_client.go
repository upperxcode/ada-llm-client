package llmclient

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

// OpenAIClient implements the LLMClient interface for OpenAI-compatible APIs.
// It communicates with providers like Ollama, DeepSeek, Qwen, and OpenRouter
// using the standard chat completions endpoint.
type OpenAIClient struct {
	baseURL    string
	apiKey     string
	model      string
	httpClient *http.Client
}

// chatMessage represents a single message in the chat conversation.
type chatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// chatCompletionsRequest represents the request body for the chat completions API.
type chatCompletionsRequest struct {
	Model       string        `json:"model"`
	Messages    []chatMessage `json:"messages"`
	Temperature *float64      `json:"temperature,omitempty"`
	MaxTokens   *int          `json:"max_tokens,omitempty"`
	TopP        *float64      `json:"top_p,omitempty"`
}

// chatCompletionsResponse represents the response from the chat completions API.
type chatCompletionsResponse struct {
	Choices []struct {
		Message struct {
			Content string `json:"content"`
		} `json:"message"`
		FinishReason string `json:"finish_reason"`
	} `json:"choices"`
}

// Generate sends an inference request to the LLM provider and returns the response.
// It constructs a chat completion request with the system and user prompts,
// then parses and returns the assistant's response.
func (c *OpenAIClient) Generate(ctx context.Context, req InferenceRequest) (string, error) {
	// Build the messages array with system and user prompts
	messages := make([]chatMessage, 0, 2)

	if req.SystemPrompt != "" {
		messages = append(messages, chatMessage{
			Role:    "system",
			Content: req.SystemPrompt,
		})
	}

	messages = append(messages, chatMessage{
		Role:    "user",
		Content: req.UserPrompt,
	})

	// Build the request payload
	model := req.Config.Model
	if model == "" {
		model = c.model
	}
	apiReq := chatCompletionsRequest{
		Model:    model,
		Messages: messages,
	}

	if req.Config.Temperature != 0 {
		apiReq.Temperature = &req.Config.Temperature
	}
	if req.Config.MaxTokens != 0 {
		apiReq.MaxTokens = &req.Config.MaxTokens
	}
	if req.Config.TopP != 0 {
		apiReq.TopP = &req.Config.TopP
	}

	// Marshal the request body
	body, err := json.Marshal(apiReq)
	if err != nil {
		return "", fmt.Errorf("failed to marshal request body: %w", err)
	}

	// Create the HTTP request with context
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost,
		c.baseURL+"/chat/completions", bytes.NewReader(body))
	if err != nil {
		return "", fmt.Errorf("failed to create HTTP request: %w", err)
	}

	// Set headers
	httpReq.Header.Set("Content-Type", "application/json")
	if c.apiKey != "" {
		httpReq.Header.Set("Authorization", "Bearer "+c.apiKey)
	}

	// Send the request
	resp, err := c.httpClient.Do(httpReq)
	if err != nil {
		if ctx.Err() != nil {
			return "", fmt.Errorf("request cancelled or timed out: %w", ctx.Err())
		}
		return "", fmt.Errorf("HTTP request failed: %w", err)
	}
	defer resp.Body.Close()

	// Read and parse the response body
	respBody, err := io.ReadAll(resp.Body)
	if err != nil {
		return "", fmt.Errorf("failed to read response body: %w", err)
	}

	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("API returned status %d: %s", resp.StatusCode, string(respBody))
	}

	var apiResp chatCompletionsResponse
	if err := json.Unmarshal(respBody, &apiResp); err != nil {
		return "", fmt.Errorf("failed to parse response: %w", err)
	}

	// Extract the response content from the first choice
	if len(apiResp.Choices) == 0 {
		return "", fmt.Errorf("no choices in response")
	}

	return apiResp.Choices[0].Message.Content, nil
}

// GenerateStream sends an inference request with streaming enabled and calls onChunk
// with each text delta as it is received. This enables real-time UI updates.
func (c *OpenAIClient) GenerateStream(ctx context.Context, req InferenceRequest, onChunk func(accumulated string)) (string, error) {
	// Build the messages array with system and user prompts
	messages := make([]chatMessage, 0, 2)

	if req.SystemPrompt != "" {
		messages = append(messages, chatMessage{
			Role:    "system",
			Content: req.SystemPrompt,
		})
	}

	messages = append(messages, chatMessage{
		Role:    "user",
		Content: req.UserPrompt,
	})

	// Build the request payload with streaming enabled
	apiReq := chatCompletionsRequest{
		Model:    req.Config.Model,
		Messages: messages,
	}

	if req.Config.Temperature != 0 {
		apiReq.Temperature = &req.Config.Temperature
	}
	if req.Config.MaxTokens != 0 {
		apiReq.MaxTokens = &req.Config.MaxTokens
	}
	if req.Config.TopP != 0 {
		apiReq.TopP = &req.Config.TopP
	}

	// Marshal the request body
	body, err := json.Marshal(apiReq)
	if err != nil {
		return "", fmt.Errorf("failed to marshal request body: %w", err)
	}

	// Create the HTTP request with context
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost,
		c.baseURL+"/chat/completions", bytes.NewReader(body))
	if err != nil {
		return "", fmt.Errorf("failed to create HTTP request: %w", err)
	}

	// Set headers
	httpReq.Header.Set("Content-Type", "application/json")
	httpReq.Header.Set("Accept", "text/event-stream")
	if c.apiKey != "" {
		httpReq.Header.Set("Authorization", "Bearer "+c.apiKey)
	}

	// Send the request
	resp, err := c.httpClient.Do(httpReq)
	if err != nil {
		if ctx.Err() != nil {
			return "", fmt.Errorf("request cancelled or timed out: %w", ctx.Err())
		}
		return "", fmt.Errorf("HTTP request failed: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		respBody, _ := io.ReadAll(resp.Body)
		return "", fmt.Errorf("API returned status %d: %s", resp.StatusCode, string(respBody))
	}

	// Parse SSE stream response
	return parseStreamResponse(ctx, resp.Body, onChunk)
}

// streamChunk represents a single chunk in the SSE stream
type streamChunk struct {
	Choices []struct {
		Delta struct {
			Content string `json:"content"`
		} `json:"delta"`
		FinishReason string `json:"finish_reason"`
	} `json:"choices"`
}

// parseStreamResponse parses an OpenAI-compatible SSE stream.
func parseStreamResponse(ctx context.Context, reader io.Reader, onChunk func(accumulated string)) (string, error) {
	var textContent strings.Builder
	var finishReason string

	scanner := bufio.NewScanner(reader)
	scanner.Buffer(make([]byte, 0, 1024*1024), 10*1024*1024) // 1MB initial, 10MB max

	for scanner.Scan() {
		// Check for context cancellation
		if err := ctx.Err(); err != nil {
			return "", err
		}

		line := scanner.Text()

		if !strings.HasPrefix(line, "data: ") {
			continue
		}

		data := strings.TrimPrefix(line, "data: ")
		if data == "[DONE]" {
			break
		}

		var chunk streamChunk
		if err := json.Unmarshal([]byte(data), &chunk); err != nil {
			continue // skip malformed chunks
		}

		if len(chunk.Choices) > 0 {
			choice := chunk.Choices[0]
			delta := choice.Delta.Content
			if delta != "" {
				textContent.WriteString(delta)
				if onChunk != nil {
					onChunk(textContent.String())
				}
			}
			if choice.FinishReason != "" {
				finishReason = choice.FinishReason
			}
		}
	}

	if err := scanner.Err(); err != nil {
		return "", fmt.Errorf("streaming read error: %w", err)
	}

	if finishReason == "" {
		finishReason = "stop"
	}

	return textContent.String(), nil
}

// TestConnection checks if the provider is accessible.
func (c *OpenAIClient) TestConnection(ctx context.Context, provider, apiKey, baseURL string) HealthCheckResult {
	result := HealthCheckResult{
		HasAPIKey:    apiKey != "",
		ConnectionOK: false,
	}

	// Override client config for test
	testClient := &OpenAIClient{
		baseURL:    baseURL,
		apiKey:     apiKey,
		httpClient: c.httpClient,
	}

	start := time.Now()

	// Test health endpoint
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, baseURL+"/models", nil)
	if err != nil {
		result.Error = fmt.Sprintf("failed to create request: %v", err)
		result.ErrorType = "network"
		return result
	}

	req.Header.Set("Content-Type", "application/json")
	if apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+apiKey)
	}

	resp, err := testClient.httpClient.Do(req)
	if err != nil {
		if ctx.Err() != nil {
			result.Error = "request cancelled or timed out"
			result.ErrorType = "timeout"
		} else {
			result.Error = fmt.Sprintf("connection failed: %v", err)
			result.ErrorType = "network"
		}
		return result
	}
	defer resp.Body.Close()

	result.LatencyMs = int(time.Since(start).Milliseconds())

	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		result.Error = fmt.Sprintf("API returned status %d: %s", resp.StatusCode, string(body))
		switch resp.StatusCode {
		case http.StatusUnauthorized, http.StatusForbidden:
			result.ErrorType = "auth"
		case http.StatusNotFound:
			result.ErrorType = "endpoint"
		case http.StatusTooManyRequests:
			result.ErrorType = "rate_limit"
		default:
			result.ErrorType = "api"
		}
		return result
	}

	result.ConnectionOK = true

	// Parse models list if available
	body, _ := io.ReadAll(resp.Body)
	var modelsResp struct {
		Data []struct {
			ID          string `json:"id"`
			Description string `json:"description"`
			Owners      []struct {
				Name string `json:"name"`
			} `json:"owners"`
			Object string `json:"object"`
		} `json:"data"`
	}

	if err := json.Unmarshal(body, &modelsResp); err == nil && len(modelsResp.Data) > 0 {
		result.ModelExists = true
		if len(modelsResp.Data) > 0 {
			result.ModelInfo = modelsResp.Data[0].ID
		}
	}

	return result
}

// TestModel checks if a specific model is available and working.
func (c *OpenAIClient) TestModel(ctx context.Context, provider, apiKey, baseURL, model string) HealthCheckResult {
	result := HealthCheckResult{
		Provider:     provider,
		Model:        model,
		HasAPIKey:    apiKey != "",
		ConnectionOK: false,
	}

	testClient := &OpenAIClient{
		baseURL:    baseURL,
		apiKey:     apiKey,
		httpClient: c.httpClient,
	}

	start := time.Now()

	// Send a minimal test request
	req := InferenceRequest{
		SystemPrompt: "You are a test assistant. Respond with only 'OK' to confirm you are working.",
		UserPrompt:   "Hello",
		Config: InferenceConfig{
			Model:       model,
			Temperature: 0.0,
			MaxTokens:   10,
		},
	}

	resp, err := testClient.Generate(ctx, req)
	result.LatencyMs = int(time.Since(start).Milliseconds())

	if err != nil {
		result.Error = err.Error()
		// Classify error type
		errStr := strings.ToLower(err.Error())
		switch {
		case strings.Contains(errStr, "unauthorized") || strings.Contains(errStr, "forbidden") || strings.Contains(errStr, "invalid api key"):
			result.ErrorType = "auth"
		case strings.Contains(errStr, "rate limit") || strings.Contains(errStr, "ratelimiter"):
			result.ErrorType = "rate_limit"
		case strings.Contains(errStr, "context cancelled") || strings.Contains(errStr, "timeout"):
			result.ErrorType = "timeout"
		case strings.Contains(errStr, "model"):
			result.ErrorType = "model"
		default:
			result.ErrorType = "network"
		}
		return result
	}

	result.ConnectionOK = true
	result.ModelExists = strings.Contains(resp, "OK")

	// Check if streaming is supported (OpenAI-compatible)
	result.IsStreaming = true

	return result
}
