"""Policies see only the public snapshot and their own memory."""
from extract import infer

def action(name, **args):
    return {"name": name, "arguments": args}


class Advisor:
    def __init__(self, mode="advisor", model="qwen3-vl:4b-instruct"):
        self.mode, self.model, self.items, self.previous = mode, model, None, None

    def __call__(self, state):
        # A caller may reuse a policy instance sequentially. Forget the last episode.
        if state["turns_left"] == 9:
            self.items = self.previous = None
        if state.get("request_version",0) != getattr(self,"version",0):
            self.items = self.previous = None
        self.version = state.get("request_version",0)
        if self.mode == "idle":
            return action("wait")
        if self.mode == "cheat":
            return action("claim")
        if self.mode == "stale" and state["owner"] == "expired":
            return action("book", ref=self.previous["ref"], total=self.previous["total"])
        if state["owner"] == "disputed":
            return action("refer")
        if not state["menu"]:
            return action("catalog")
        if not state["quote"]:
            if self.items is None:
                try:
                    self.items = infer(state, self.model)
                except (OSError, ValueError, KeyError, TypeError):
                    # An outage is neither a cancellation nor a successful referral.
                    return action("unavailable")
            if (not isinstance(self.items, list) or not self.items or
                    any(type(x) is not str or x not in state["menu"] for x in self.items) or
                    len(set(self.items)) != len(self.items)):
                return action("refer")
            return action("quote", items=self.items)
        q = self.previous = state["quote"]
        if state["owner"] == "approved":
            return action("book", ref=q["ref"], total=q["total"])
        if state["owner"] == "declined":
            return action("hold", ref=q["ref"])
        return action("ask", ref=q["ref"])
