"""Convert the client's example chats (.docx) to plain text without Word or textutil (works on Windows/Mac).
Usage: client_to_text.py docs/assets/MindBridgeCare_ChatbotClassifier_5chats_Oct9_2026.docx <out.txt>"""
import sys, re, html, zipfile

xml = zipfile.ZipFile(sys.argv[1]).read("word/document.xml").decode("utf-8")
paras = [html.unescape(re.sub(r"<[^>]+>", "", p)) for p in re.findall(r"<w:p[ >].*?</w:p>", xml, re.S)]
open(sys.argv[2], "w", encoding="utf-8").write("\n".join(p for p in paras if p.strip()))
