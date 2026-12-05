"""Thinking off, in a dialect that sets `drop_empty_think`: a `</think>` or an empty `<think></think>` block the
model opens its reply with is dropped. Any other text, a `<think>` block with text or one never closed included, is
the answer's, and a call after it is still a call."""
import unittest

from serve.frontend import OutputParser
from serve.models.qwen4 import Qwen4, Qwen4Parser

WIDTHS = (1, 2, 3, 7, 100_000)
LS = [{"name": "ls", "parameters": {"type": "object", "properties": {}}}]
CALL = "<tool_call>\n<function=ls>\n</function>\n</tool_call>"


def run(text, width, thinking=False, cls=Qwen4Parser, tools=None, stream_tools=False):
    p = cls(thinking=thinking, tools=tools, stream_tools=stream_tools)
    out = []
    for i in range(0, len(text), width):
        out += p.feed(text[i:i + width])
    return out + p.finish()


def joined(evs, kind):
    return "".join(e.text for e in evs if e.kind == kind)


def calls(evs):
    return [e.call.name for e in evs if e.kind == "tool_call"]


class EmptyThinkBlock(unittest.TestCase):
    def test_a_leading_close_tag_is_dropped(self):
        for text in ("</think>\n\nThe image shows a cat.", "\n</think>The image shows a cat.",
                     " </think>\nThe image shows a cat."):
            for width in WIDTHS:
                with self.subTest(text=text[:12], width=width):
                    evs = run(text, width)
                    self.assertEqual(joined(evs, "content"), "The image shows a cat.")
                    self.assertEqual([e.kind for e in evs if e.kind == "reasoning"], [])

    def test_a_leading_empty_block_is_dropped(self):
        for text in ("<think></think>The image shows a cat.", "<think>\n\n</think>\n\nThe image shows a cat.",
                     "\n<think> </think>\nThe image shows a cat."):
            for width in WIDTHS:
                with self.subTest(text=text[:14], width=width):
                    evs = run(text, width)
                    self.assertEqual(joined(evs, "content"), "The image shows a cat.")
                    self.assertEqual([e.kind for e in evs if e.kind == "reasoning"], [])

    def test_a_block_with_text_is_the_answer(self):
        for text in ("<think>A cat on a mat.</think>\n\nThe image shows a cat.", "<think>never closed, all of it text"):
            for width in WIDTHS:
                with self.subTest(text=text[:14], width=width):
                    evs = run(text, width)
                    self.assertEqual(joined(evs, "content"), text)
                    self.assertEqual(joined(evs, "reasoning"), "")

    def test_a_call_after_the_opening_is_a_call(self):
        for lead in ("", "</think>\n", "<think></think>\n", "<think>\n"):
            for stream_tools in (False, True):
                for width in WIDTHS:
                    with self.subTest(lead=lead, stream_tools=stream_tools, width=width):
                        evs = run(lead + CALL, width, tools=LS, stream_tools=stream_tools)
                        self.assertEqual(calls(evs), ["ls"])
                        self.assertEqual(joined(evs, "content"), lead if lead == "<think>\n" else "")
        evs = Qwen4().parser(False, LS)
        out = evs.feed("<think></think>" + CALL) + evs.finish()
        self.assertEqual(calls(out), ["ls"])

    def test_a_later_tag_is_text(self):
        text = "Close the block with `</think>` and then </think> again."
        for width in WIDTHS:
            with self.subTest(width=width):
                self.assertEqual(joined(run(text, width), "content"), text)

    def test_only_the_first_tag_is_dropped(self):
        for width in WIDTHS:
            with self.subTest(width=width):
                self.assertEqual(joined(run("</think></think>x", width), "content"), "</think>x")
                self.assertEqual(joined(run("<think></think><think></think>x", width), "content"),
                                 "<think></think>x")

    def test_a_reply_that_starts_like_a_tag_is_kept(self):
        for text in ("</th", "<", "<thi", "<think>", "<think></thi", "</thinking> is a tag", "<thinking> is a tag",
                     "<tool", "Use <think> tags.", "", "  \n", "\r\n</think>x"):
            for width in WIDTHS:
                with self.subTest(text=text, width=width):
                    want = "x" if text == "\r\n</think>x" else text
                    self.assertEqual(joined(run(text, width), "content"), want)

    def test_the_tradeoff_a_reply_that_is_only_the_tag(self):
        # with thinking off a reply opening with `</think>` is taken as the stray tag, even when it is all there is
        self.assertEqual(joined(run("</think>", 100_000), "content"), "")
        self.assertEqual(joined(run("</think> is the closing tag.", 100_000), "content"), " is the closing tag.")

    def test_thinking_on_is_unchanged(self):
        for width in WIDTHS:
            with self.subTest(width=width):
                evs = run("plan</think>answer", width, thinking=True)
                self.assertEqual(joined(evs, "reasoning"), "plan")
                self.assertEqual(joined(evs, "content"), "answer")

    def test_a_dialect_that_does_not_opt_in_is_unchanged(self):
        for text in ("</think>The image shows a cat.", "<think></think>The image shows a cat."):
            for width in WIDTHS:
                with self.subTest(text=text[:10], width=width):
                    self.assertEqual(joined(run(text, width, cls=OutputParser), "content"), text)


if __name__ == "__main__":
    unittest.main()
