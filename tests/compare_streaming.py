"""
Interactive Streaming vs Standard Comparison Test

This script demonstrates the difference between:
1. Standard (Non-Streaming): Wait → Complete Response
2. Streaming (SSE): Tokens appear in real-time

Run with: python tests/compare_streaming.py
Or: make compare
"""

import requests
import json
import time
import sys
from typing import List, Tuple

BASE_URL = "http://localhost:8000/api/v1"

# ANSI color codes for better visualization
class Colors:
    HEADER = '\033[95m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'

def print_header(text: str):
    """Print a styled header."""
    print(f"\n{Colors.BOLD}{Colors.CYAN}{'=' * 70}{Colors.ENDC}")
    print(f"{Colors.BOLD}{Colors.CYAN}{text.center(70)}{Colors.ENDC}")
    print(f"{Colors.BOLD}{Colors.CYAN}{'=' * 70}{Colors.ENDC}\n")

def print_section(text: str):
    """Print a section header."""
    print(f"\n{Colors.BOLD}{Colors.YELLOW}{text}{Colors.ENDC}")
    print(f"{Colors.YELLOW}{'-' * len(text)}{Colors.ENDC}")

def print_success(text: str):
    """Print success message."""
    print(f"{Colors.GREEN}[OK]{Colors.ENDC} {text}")

def print_info(text: str):
    """Print info message."""
    print(f"{Colors.BLUE}[INFO]{Colors.ENDC} {text}")

def print_error(text: str):
    """Print error message."""
    print(f"{Colors.RED}[ERROR]{Colors.ENDC} {text}")

def allocate_session(max_tokens: int = 128) -> str:
    """Allocate a GPT session and return UUID."""
    try:
        response = requests.post(
            f"{BASE_URL}/allocate",
            json={
                "system_prompt": "You are a helpful assistant.",
                "temperature": 0.7,
                "max_new_tokens": max_tokens
            },
            timeout=10
        )
        response.raise_for_status()
        uuid = response.json()["gpt_uuid"]
        print_success(f"Session allocated: {uuid[:8]}...")
        return uuid
    except Exception as e:
        print_error(f"Failed to allocate session: {e}")
        sys.exit(1)

def test_standard(uuid: str, prompt: str) -> Tuple[str, float, float]:
    """
    Test standard (non-streaming) endpoint.
    Returns: (response, total_time, first_token_time)
    """
    print_section("Testing Standard (Non-Streaming)")
    print_info(f"Prompt: \"{prompt}\"")
    print_info("Waiting for complete response...")
    
    start_time = time.time()
    
    try:
        response = requests.post(
            f"{BASE_URL}/generate",
            json={
                "gpt_uuid": uuid,
                "prompt": prompt,
                "history": []
            },
            timeout=30
        )
        response.raise_for_status()
        
        total_time = time.time() - start_time
        data = response.json()
        answer = data["answer"]
        
        # For standard, first_token_time = total_time (all at once)
        first_token_time = total_time
        
        # Show result
        print(f"\n{Colors.BOLD}Response:{Colors.ENDC}")
        print(f"{Colors.GREEN}{answer}{Colors.ENDC}")
        
        return answer, total_time, first_token_time
        
    except Exception as e:
        print_error(f"Standard generation failed: {e}")
        return "", 0.0, 0.0

def test_streaming(uuid: str, prompt: str) -> Tuple[str, float, float]:
    """
    Test streaming (SSE) endpoint.
    Returns: (response, total_time, first_token_time)
    """
    print_section("Testing Streaming (SSE)")
    print_info(f"Prompt: \"{prompt}\"")
    print_info("Watching tokens arrive in real-time...")
    
    start_time = time.time()
    first_token_time = None
    full_response = ""
    token_count = 0
    
    print(f"\n{Colors.BOLD}Response (streaming):{Colors.ENDC}")
    print(Colors.GREEN, end='', flush=True)
    
    try:
        response = requests.post(
            f"{BASE_URL}/generate/stream",
            json={
                "gpt_uuid": uuid,
                "prompt": prompt,
                "history": []
            },
            stream=True,
            timeout=30
        )
        response.raise_for_status()
        
        # Process SSE events
        for line in response.iter_lines():
            if line:
                line_text = line.decode('utf-8')
                
                if line_text.startswith('data: '):
                    data_str = line_text[6:]
                    
                    if data_str == '[DONE]':
                        break
                    
                    try:
                        data = json.loads(data_str)
                        
                        if 'delta' in data:
                            token = data['delta']
                            
                            # Record first token time
                            if first_token_time is None:
                                first_token_time = time.time() - start_time
                            
                            # Print token immediately (real-time effect!)
                            print(token, end='', flush=True)
                            full_response += token
                            token_count += 1
                        
                        if 'error' in data:
                            print(f"\n{Colors.RED}[ERROR] {data['error']}{Colors.ENDC}")
                            break
                    
                    except json.JSONDecodeError:
                        pass
        
        print(Colors.ENDC)  # Reset color
        
        total_time = time.time() - start_time
        
        if first_token_time is None:
            first_token_time = total_time
        
        return full_response, total_time, first_token_time
        
    except Exception as e:
        print(f"\n{Colors.ENDC}")
        print_error(f"Streaming generation failed: {e}")
        return "", 0.0, 0.0

def compare_results(standard_time: float, standard_first: float, 
                   streaming_time: float, streaming_first: float):
    """Display comparison metrics."""
    print_section("Performance Comparison")
    
    # First token latency
    print(f"\n{Colors.BOLD}First Token Latency:{Colors.ENDC}")
    print(f"  Standard:  {standard_first*1000:>6.0f}ms (wait for complete response)")
    print(f"  Streaming: {streaming_first*1000:>6.0f}ms (first token arrives)")
    
    if streaming_first > 0:
        speedup = standard_first / streaming_first
        print(f"  {Colors.GREEN}→ Streaming feels {speedup:.1f}x faster!{Colors.ENDC}")
    
    # Total time
    print(f"\n{Colors.BOLD}Total Generation Time:{Colors.ENDC}")
    print(f"  Standard:  {standard_time*1000:>6.0f}ms")
    print(f"  Streaming: {streaming_time*1000:>6.0f}ms")
    print(f"  {Colors.BLUE}→ Same total time (same GPU work){Colors.ENDC}")
    
    # User experience
    print(f"\n{Colors.BOLD}User Experience:{Colors.ENDC}")
    print(f"  Standard:  Wait {standard_time:.1f}s → See everything at once")
    print(f"  Streaming: Wait {streaming_first:.1f}s → See text typing out")
    print(f"  {Colors.GREEN}→ Streaming provides immediate feedback!{Colors.ENDC}")

def run_test(test_name: str, prompt: str, max_tokens: int = 128):
    """Run a complete test with both patterns."""
    print_header(f"Test: {test_name}")
    
    # Allocate session
    print_section("Step 1: Allocate Session")
    uuid = allocate_session(max_tokens)
    
    # Test standard
    standard_response, standard_time, standard_first = test_standard(uuid, prompt)
    
    # Small delay between tests
    time.sleep(0.5)
    
    # Test streaming
    streaming_response, streaming_time, streaming_first = test_streaming(uuid, prompt)
    
    # Compare results
    compare_results(standard_time, standard_first, streaming_time, streaming_first)
    
    # Validate responses match
    if standard_response and streaming_response:
        if standard_response.strip() == streaming_response.strip():
            print_success("\nResponses match perfectly!")
        else:
            print_info("\nResponses differ (due to temperature/sampling)")
    
    return True

def show_menu():
    """Display interactive menu."""
    print_header("LLM API: Streaming vs Non-Streaming Comparison")
    
    print("This tool demonstrates the difference between two response patterns:\n")
    print(f"{Colors.BOLD}1. Standard (Non-Streaming):{Colors.ENDC}")
    print("   - Traditional request-response")
    print("   - Wait for complete answer")
    print("   - Simple but high perceived latency\n")
    
    print(f"{Colors.BOLD}2. Streaming (SSE):{Colors.ENDC}")
    print("   - Server-Sent Events")
    print("   - Tokens appear in real-time")
    print("   - Complex but great user experience\n")
    
    print(f"{Colors.BOLD}Select a test scenario:{Colors.ENDC}\n")
    print("  1. Quick test (one sentence)")
    print("  2. Standard test (paragraph)")
    print("  3. Long test (detailed explanation)")
    print("  4. Very short (single word)")
    print("  5. Custom prompt")
    print("  6. Exit\n")

def main():
    """Main interactive loop."""
    # Check if server is running
    try:
        response = requests.get(f"{BASE_URL.rsplit('/', 2)[0]}/docs", timeout=2)
    except:
        print_error("Server is not running!")
        print_info("Start the server with: python -m uvicorn app.main:app --host 0.0.0.0 --port 8000")
        sys.exit(1)
    
    test_scenarios = {
        "1": ("Quick Answer", "What is the capital of France?", 50),
        "2": ("Paragraph", "Explain how a neural network works in simple terms.", 128),
        "3": ("Long Explanation", "Explain the concept of machine learning and provide examples.", 256),
        "4": ("Single Word", "What is 2+2? Answer with just the number.", 10),
    }
    
    while True:
        show_menu()
        
        choice = input(f"{Colors.BOLD}Enter your choice (1-6): {Colors.ENDC}").strip()
        
        if choice == "6":
            print_success("\nGoodbye!")
            break
        
        elif choice in test_scenarios:
            test_name, prompt, max_tokens = test_scenarios[choice]
            run_test(test_name, prompt, max_tokens)
            input(f"\n{Colors.BOLD}Press Enter to continue...{Colors.ENDC}")
        
        elif choice == "5":
            print("\n")
            prompt = input(f"{Colors.BOLD}Enter your prompt: {Colors.ENDC}").strip()
            if prompt:
                max_tokens_str = input(f"{Colors.BOLD}Max tokens (default 128): {Colors.ENDC}").strip()
                max_tokens = int(max_tokens_str) if max_tokens_str.isdigit() else 128
                run_test("Custom", prompt, max_tokens)
                input(f"\n{Colors.BOLD}Press Enter to continue...{Colors.ENDC}")
        
        else:
            print_error("Invalid choice. Please select 1-6.")
            time.sleep(1)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print(f"\n\n{Colors.YELLOW}Interrupted by user{Colors.ENDC}")
        sys.exit(0)
    except Exception as e:
        print_error(f"Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
