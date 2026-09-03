import re
from pathlib import Path
from typing import List, Set, Optional
from dataclasses import dataclass, field


@dataclass
class ParsedPrompt:
    """Structured representation of a parsed prompt."""
    original_prompt: str
    cleaned_prompt: str
    explicit_filenames: List[str] = field(default_factory=list)
    has_deictic_reference: bool = False


class PromptParser:
    """Parser for detecting explicit @mentions and deictic file references in prompts."""
    MENTION_PATTERN = re.compile(r'@([A-Za-z0-9_\-\.\s]+?\.(?:pdf|txt|docx|doc|md|csv|png|jpg|jpeg)|@[A-Za-z0-9_\-\.]+)', re.IGNORECASE)

    DEICTIC_KEYWORDS = [
        "this report", "this document", "this paper", "this file", "this text",
        "that report", "that document", "that paper", "that file", "that text",
        "these reports", "these documents", "these papers", "these files", "these texts",
        "those reports", "those documents", "those papers", "those files", "those texts",
        "here", "there", "the previous document", "the document before this one",
        "the report above", "the report below", "previous", "next", "above", "below",
        "context", "history", "all reports", "all documents", "all papers", "all files", "all texts",
        "both reports", "both documents", "both papers", "both files", "both texts", "all",
        "the document", "the file", "the text", "the given file"
    ]

    @classmethod
    def parse(classmethod_or_self, prompt: str, available_filenames: Optional[List[str]] = None) -> ParsedPrompt:
        """Parse prompt for explicit @mentions and deictic phrases.
        
        Args:
            prompt: User's raw text prompt.
            available_filenames: Optional list of filenames currently in the active conversation
                                 to match mentions without explicit file extensions.
        """
        if not prompt or not prompt.strip():
            return ParsedPrompt(original_prompt="", cleaned_prompt="")

        explicit_files: Set[str] = set()
        cleaned_prompt = prompt

        # 1. Match explicit @mentions
        raw_mentions = re.findall(r'@([A-Za-z0-9_\-\.\s]+?\.(?:pdf|txt|docx|doc|md|csv)|[A-Za-z0-9_\-\.]+)', prompt)
        for mention in raw_mentions:
            clean_mention = mention.strip()
            # Remove mention token from cleaned prompt
            cleaned_prompt = cleaned_prompt.replace(f"@{mention}", "").strip()
            explicit_files.add(clean_mention)

            # Match against available conversation filenames if extension is omitted (e.g. @Blood_Report)
            if available_filenames:
                for target_fn in available_filenames:
                    stem = Path(target_fn).stem.lower() if '.' in target_fn else target_fn.lower()
                    if clean_mention.lower() == stem or clean_mention.lower() == target_fn.lower():
                        explicit_files.add(target_fn)

        # Cleanup extra whitespace left by removed @mentions
        cleaned_prompt = re.sub(r'\s+', ' ', cleaned_prompt).strip()

        # 2. Check for deictic / implicit references
        prompt_lower = prompt.lower()
        has_deictic = any(keyword in prompt_lower for keyword in PromptParser.DEICTIC_KEYWORDS)

        return ParsedPrompt(
            original_prompt=prompt,
            cleaned_prompt=cleaned_prompt if cleaned_prompt else prompt,
            explicit_filenames=list(explicit_files),
            has_deictic_reference=has_deictic,
        )
