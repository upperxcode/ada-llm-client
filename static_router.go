// Package llmclient provides a static response router for deterministic,
// token-saving responses to common greetings and questions.
package llmclient

import (
	_ "embed"
	"encoding/json"
	"strings"
	"sync"
)

//go:embed responses.json
var defaultResponsesJSON []byte

// StaticRouter provides fast, deterministic responses to common inputs
// without consuming LLM tokens or GPU resources.
type StaticRouter struct {
	responses map[string]string
	mu        sync.RWMutex
}

// globalRouter is the singleton instance used by CheckStaticResponse
var globalRouter *StaticRouter
var routerOnce sync.Once

// NewStaticRouter creates a new StaticRouter, loading responses from the
// embedded JSON file. This is the recommended way to initialize the router.
func NewStaticRouter() (*StaticRouter, error) {
	return NewStaticRouterFromFile("responses.json")
}

// NewStaticRouterFromFile creates a StaticRouter from a JSON file path.
// This allows for custom response mappings.
func NewStaticRouterFromFile(filePath string) (*StaticRouter, error) {
	data, err := readFile(filePath)
	if err != nil {
		return nil, err
	}

	var responses map[string]string
	if err := json.Unmarshal(data, &responses); err != nil {
		return nil, err
	}

	return &StaticRouter{responses: responses}, nil
}

// NewStaticRouterFromJSON creates a StaticRouter from raw JSON data.
// Useful for testing or dynamic loading.
func NewStaticRouterFromJSON(data []byte) (*StaticRouter, error) {
	var responses map[string]string
	if err := json.Unmarshal(data, &responses); err != nil {
		return nil, err
	}

	return &StaticRouter{responses: responses}, nil
}

// readFile reads a file, falling back to embedded default if not found.
func readFile(path string) ([]byte, error) {
	data, err := readFileFromDisk(path)
	if err != nil {
		// Fall back to embedded default
		return defaultResponsesJSON, nil
	}
	return data, nil
}

// readFileFromDisk reads a file from disk (implemented separately for testability)
var readFileFromDisk = func(path string) ([]byte, error) {
	// This will be replaced by actual file reading in production
	return nil, nil
}

// GetGlobalRouter returns the singleton StaticRouter instance.
// It loads the embedded responses.json on first call.
func GetGlobalRouter() *StaticRouter {
	routerOnce.Do(func() {
		globalRouter = &StaticRouter{
			responses: loadEmbeddedResponses(),
		}
	})
	return globalRouter
}

// loadEmbeddedResponses parses the embedded JSON into a map.
func loadEmbeddedResponses() map[string]string {
	var responses map[string]string
	json.Unmarshal(defaultResponsesJSON, &responses)
	return responses
}

// Match checks if the input matches a known static response.
// Returns the response and true if found, empty string and false otherwise.
func (sr *StaticRouter) Match(input string) (string, bool) {
	sr.mu.RLock()
	defer sr.mu.RUnlock()

	cleaned := normalizeInput(input)
	response, exists := sr.responses[cleaned]
	return response, exists
}

// CheckStaticResponse is a convenience function that uses the global router.
// This is the primary entry point for static response checking.
func CheckStaticResponse(input string) (string, bool) {
	return GetGlobalRouter().Match(input)
}

// normalizeInput prepares user input for lookup by:
// - Converting to lowercase
// - Trimming whitespace
// - Removing common punctuation
func normalizeInput(input string) string {
	// Trim and lowercase
	cleaned := strings.TrimSpace(strings.ToLower(input))

	// Remove common punctuation
	cleaned = strings.NewReplacer(
		"!", "",
		"?", "",
		".", "",
		",", "",
		";", "",
		":", "",
		"...", "",
	).Replace(cleaned)

	// Collapse multiple spaces
	for strings.Contains(cleaned, "  ") {
		cleaned = strings.ReplaceAll(cleaned, "  ", " ")
	}

	return cleaned
}

// Reload reloads the router from the embedded JSON file.
// Useful if the embedded data changes (though rare with embed directive).
func (sr *StaticRouter) Reload() error {
	sr.mu.Lock()
	defer sr.mu.Unlock()

	sr.responses = loadEmbeddedResponses()
	return nil
}

// GetAllResponses returns a copy of all static responses (for debugging).
func (sr *StaticRouter) GetAllResponses() map[string]string {
	sr.mu.RLock()
	defer sr.mu.RUnlock()

	result := make(map[string]string, len(sr.responses))
	for k, v := range sr.responses {
		result[k] = v
	}
	return result
}

// AddResponse adds or updates a response (useful for runtime customization).
func (sr *StaticRouter) AddResponse(key, response string) {
	sr.mu.Lock()
	defer sr.mu.Unlock()

	sr.responses[normalizeInput(key)] = response
}

// RemoveResponse removes a response by key.
func (sr *StaticRouter) RemoveResponse(key string) bool {
	sr.mu.Lock()
	defer sr.mu.Unlock()

	normalized := normalizeInput(key)
	if _, exists := sr.responses[normalized]; exists {
		delete(sr.responses, normalized)
		return true
	}
	return false
}