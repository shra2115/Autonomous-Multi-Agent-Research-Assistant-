"""
CLI entry point for the Autonomous Multi-Agent Research Assistant.

Usage:
    python main.py "What are the latest developments in solid-state batteries?"
"""

from __future__ import annotations

import argparse
import sys

from agents.orchestrator import ResearchOrchestrator


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the autonomous multi-agent research pipeline on a topic."
    )
    parser.add_argument("topic", help="The research question or topic to investigate.")
    parser.add_argument(
        "--persist-dir",
        default=None,
        help="Optional custom directory for the vector store (defaults to config).",
    )
    args = parser.parse_args()

    orchestrator = ResearchOrchestrator(persist_directory=args.persist_dir)
    state = orchestrator.run(args.topic)

    print("\n" + "=" * 70)
    print(state.report_markdown)
    print("=" * 70)
    print(f"\nFull report saved to: {state.report_path}\n")


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    except Exception as exc:
        message = str(exc).lower()
        if "connect" in message or "connection" in message:
            print(
                "\nError: couldn't reach the local LLM. This project runs on a free, "
                "local model via Ollama by default.\n\n"
                "  1. Install Ollama: https://ollama.com/download\n"
                "  2. Pull a model:   ollama pull llama3.2\n"
                "  3. Make sure it's running (it usually starts automatically; "
                "otherwise run `ollama serve`)\n\n"
                "If you'd rather use a hosted model instead, set ANTHROPIC_API_KEY "
                "or OPENAI_API_KEY in your .env file.\n",
                file=sys.stderr,
            )
            sys.exit(1)
        raise
