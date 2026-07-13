package llmclient

import (
	"testing"
)

func TestStaticRouter_Match(t *testing.T) {
	router := GetGlobalRouter()

	tests := []struct {
		input          string
		expectedExists bool
		containsResp   string
	}{
		{"hello", true, "Hello! I am Ada"},
		{"hi", true, "Hello! I am Ada"},
		{"oi", true, "Olá! Eu sou a Ada"},
		{"olá", true, "Olá! Eu sou a Ada"},
		{"Hello", true, "Hello! I am Ada"}, // Case insensitive
		{"HELLO", true, "Hello! I am Ada"}, // Uppercase
		{"hello!", true, "Hello! I am Ada"}, // With punctuation
		{"hi?", true, "Hello! I am Ada"},    // With question mark
		{"what is your name", true, "My name is Ada"},
		{"unknown input", false, ""},
		{"help me with something", false, ""}, // Not exact match
	}

	for _, tt := range tests {
		resp, exists := router.Match(tt.input)
		if exists != tt.expectedExists {
			t.Errorf("Match(%q): expected exists=%v, got %v", tt.input, tt.expectedExists, exists)
		}
		if exists && !contains(resp, tt.containsResp) {
			t.Errorf("Match(%q): expected response to contain %q, got %q", tt.input, tt.containsResp, resp)
		}
	}
}

func contains(s, substr string) bool {
	return len(s) >= len(substr) && (s == substr || len(s) > 0 && containsHelper(s, substr))
}

func containsHelper(s, substr string) bool {
	for i := 0; i <= len(s)-len(substr); i++ {
		if s[i:i+len(substr)] == substr {
			return true
		}
	}
	return false
}

func TestNormalizeInput(t *testing.T) {
	tests := []struct {
		input    string
		expected string
	}{
		{"Hello", "hello"},
		{"  hello  ", "hello"},
		{"Hello!", "hello"},
		{"Hello?", "hello"},
		{"Hello, world!", "hello world"},
		{"What is your name???", "what is your name"},
		{"  Hello!   World?  ", "hello world"},
	}

	for _, tt := range tests {
		result := normalizeInput(tt.input)
		if result != tt.expected {
			t.Errorf("normalizeInput(%q): expected %q, got %q", tt.input, tt.expected, result)
		}
	}
}

func TestCheckStaticResponse(t *testing.T) {
	// Test using the convenience function
	resp, exists := CheckStaticResponse("hello")
	if !exists {
		t.Error("expected 'hello' to match")
	}
	if resp == "" {
		t.Error("expected non-empty response")
	}
}

func TestStaticRouter_AddRemove(t *testing.T) {
	router := &StaticRouter{responses: make(map[string]string)}

	// Add a custom response
	router.AddResponse("test custom", "Custom response")

	resp, exists := router.Match("test custom")
	if !exists {
		t.Error("expected 'test custom' to exist")
	}
	if resp != "Custom response" {
		t.Errorf("expected 'Custom response', got %q", resp)
	}

	// Remove it
	removed := router.RemoveResponse("test custom")
	if !removed {
		t.Error("expected removal to succeed")
	}

	_, exists = router.Match("test custom")
	if exists {
		t.Error("expected 'test custom' to be removed")
	}
}

func TestStaticRouter_GetAllResponses(t *testing.T) {
	router := GetGlobalRouter()
	responses := router.GetAllResponses()

	if len(responses) == 0 {
		t.Error("expected non-empty responses map")
	}

	// Check that common keys exist
	expectedKeys := []string{"hello", "hi", "oi", "olá"}
	for _, key := range expectedKeys {
		if _, exists := responses[key]; !exists {
			t.Errorf("expected key %q in responses", key)
		}
	}
}

func TestNewStaticRouterFromJSON(t *testing.T) {
	jsonData := `{"test": "Test response"}`

	router, err := NewStaticRouterFromJSON([]byte(jsonData))
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	resp, exists := router.Match("test")
	if !exists {
		t.Error("expected 'test' to exist")
	}
	if resp != "Test response" {
		t.Errorf("expected 'Test response', got %q", resp)
	}
}

func TestStaticRouter_EmptyInput(t *testing.T) {
	router := GetGlobalRouter()

	_, exists := router.Match("")
	if exists {
		t.Error("expected empty input to not match any response")
	}
}