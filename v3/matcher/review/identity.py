"""Who is reviewing, with no password and no sign-in step.

The app is open: anyone with the link can label. But "open" cannot mean "anonymous",
because the queue is handed out in reserved batches and a batch has to be reserved
*for* somebody. With no identity at all every browser is the same reviewer, every
reviewer is handed the same pairs, and twenty people spend the afternoon labelling the
same twenty rows -- the exact mixing this is meant to prevent.

So each browser silently gets an opaque session id the first time it loads the page.
That id is what leases and label ownership key on.

A display name is required on top of it before anyone can be handed work. Not for
security -- there is nothing to impersonate here -- but because a decision is only
useful if you can go back and ask the person who made it. A queue labelled by
"reviewer-4f2a1c" and "reviewer-91be03" is a queue nobody can audit, and the name was
skippable until a reviewer dismissed the prompt and labelled anyway. `named` is what
the write endpoints check; the hex fallback exists only so read-only views have
something to render.
"""

import re
import secrets

SESSION_COOKIE = "matcher_session"
NAME_COOKIE = "matcher_reviewer"
COOKIE_MAX_AGE = 180 * 24 * 3600
NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._'-]{1,31}$")


def new_session_id():
    return secrets.token_hex(8)


def normalise_name(raw):
    """Collapse whitespace; return None if what is left is not usable as a name.

    Reviewers paste names with newlines and double spaces, and "Amine", "amine  B"
    and "Amine\\nB." must not become three rows in the leaderboard.
    """
    name = " ".join(str(raw or "").split())
    return name if NAME_PATTERN.match(name) else None


def fallback_name(session_id):
    """What to show before a name is given. Never reaches a label: writes are gated."""
    return f"reviewer-{session_id[:6]}"


class Identity:
    """Session id plus display name for one request."""

    __slots__ = ("session_id", "name", "named", "is_new")

    def __init__(self, session_id, name, named, is_new):
        self.session_id = session_id
        self.name = name
        self.named = named
        self.is_new = is_new

    @classmethod
    def of(cls, request):
        existing = request.cookies.get(SESSION_COOKIE) or ""
        valid = bool(re.fullmatch(r"[0-9a-f]{16}", existing))
        session_id = existing if valid else new_session_id()
        chosen = normalise_name(request.cookies.get(NAME_COOKIE))
        return cls(session_id, chosen or fallback_name(session_id), chosen is not None, not valid)

    def attach(self, response):
        """Persist the session id so the next request lands in the same lease lane."""
        if self.is_new:
            response.set_cookie(
                SESSION_COOKIE,
                self.session_id,
                max_age=COOKIE_MAX_AGE,
                httponly=True,
                samesite="lax",
            )
        return response
