"""Check local documentation targets, CLI paths and declared root exports.

This is an offline source check. It does not validate remote URLs or Markdown
heading anchors, import the plugin, or require an AVLite installation.
"""

# AVLite discovers Python modules recursively; keep CLI setup out of discovery.
if not __name__.startswith("avlite.plugins."):
    import argparse
    import ast
    import re
    from pathlib import Path
    from urllib.parse import unquote, urlsplit

    ROOT = Path(__file__).resolve().parents[1]
    LINKS = re.compile(r"\]\(\s*(?:<([^>]+)>|([^\s)]+))(?:\s+[^)]*)?\)")
    REFERENCES = re.compile(r"^\s{0,3}\[[^\]]+\]:\s*(?:<([^>]+)>|(\S+))", re.MULTILINE)

    def check(root: Path) -> tuple[list[str], int]:
        """Return source errors and the number of local link targets checked."""
        root = root.resolve()
        errors = []
        checked = 0
        documents = sorted(root.glob("*.md"))
        for directory in ("docs", "profiles"):
            documents.extend(sorted((root / directory).rglob("*.md")))
        for document in documents:
            source = document.read_text(encoding="utf-8")
            relative = document.relative_to(root)
            # Dated reports retain commands from earlier workspace revisions.
            historical = any(
                part in {"history", "validation", "research", "proposals"}
                for part in relative.parts
            )
            if not historical:
                for match in re.finditer(
                    r"\bpython(?:3)?\s+((?:tools|test|tests)/[\w./-]+\.py)", source
                ):
                    if not (root / match.group(1)).is_file():
                        line = source.count("\n", 0, match.start()) + 1
                        errors.append(f"{relative}:{line}: missing CLI script {match.group(1)}")
            # Ignore code examples, which can deliberately contain placeholders.
            lines = []
            fence = None
            for line in source.splitlines():
                marker = re.match(r"^\s{0,3}(`{3,}|~{3,})", line)
                if marker:
                    token = marker.group(1)
                    if fence is None:
                        fence = token
                    elif token[0] == fence[0] and len(token) >= len(fence):
                        fence = None
                    lines.append("")
                else:
                    lines.append(line if fence is None else "")
            text = re.sub(r"`[^`\n]+`", "", "\n".join(lines))
            for match in list(LINKS.finditer(text)) + list(REFERENCES.finditer(text)):
                target = match.group(1) or match.group(2)
                url = urlsplit(target)
                if url.scheme or url.netloc or not url.path:
                    continue
                checked += 1
                path = (document.parent / unquote(url.path)).resolve()
                if not path.is_relative_to(root) or not path.exists():
                    line = text.count("\n", 0, match.start()) + 1
                    errors.append(
                        f"{document.relative_to(root)}:{line}: missing local target {target}"
                    )

        tree = ast.parse((root / "__init__.py").read_text(encoding="utf-8"))
        imports = {
            alias.asname or alias.name
            for node in tree.body
            if isinstance(node, ast.ImportFrom)
            for alias in node.names
        }
        declarations = [
            node.value
            for node in tree.body
            if isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets)
        ]
        if len(declarations) != 1:
            errors.append("__init__.py: expected one explicit __all__ declaration")
        else:
            names = ast.literal_eval(declarations[0])
            if len(names) != len(set(names)):
                errors.append("__init__.py: duplicate exports")
            for name in sorted(set(names) - imports):
                errors.append(f"__init__.py: export {name} is not imported")
        return errors, checked

    def main() -> int:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--root", type=Path, default=ROOT)
        args = parser.parse_args()
        errors, checked = check(args.root)
        if errors:
            print("\n".join(errors))
            return 1
        print(f"Repository checks passed: {checked} local links; root exports consistent.")
        return 0

    if __name__ == "__main__":
        raise SystemExit(main())
