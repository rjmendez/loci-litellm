"""Per-client identity for the Governor, from a header secret. Needs no LiteLLM database or virtual keys.

A caller names itself with `x-loci-client` and proves it with `x-loci-client-secret`. The owner envelope holds only
the sha256 of each client's secret (`[clients.<name>] secret_sha256`), compared in constant time. A name that is
not in the envelope, a missing secret or a wrong secret all give the same result: the caller is attributed to the
`anonymous` bucket, which has its own (small) cap, and is flagged `client_unknown`. A caller that sends no client
header at all is the anonymous bucket without the flag. Privileges (`interactive`, `rw`, a per-client cap) come
only from the envelope entry of a client that proved itself; nothing a request says about itself grants any.

Why this does not rely on LiteLLM virtual keys: a request carrying a non-master key reaches
`ProxyException("No connected db.", type=no_db_connection)` when no database is configured
(litellm/proxy/auth/user_api_key_auth.py), and the key-management endpoints raise "DB not connected". Per-client caps
therefore live in the Governor and work with or without a database. A deployment can add one for proxy-enforced
per-key budgets as well (README "Virtual keys (database)", deploy/postgres_windows.ps1).
"""
from __future__ import annotations

import hashlib
import hmac
import threading
from collections import OrderedDict
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Mapping, Optional

from loci_litellm.envelope import ClientEntry

ANONYMOUS = "anonymous"
CLIENT_HEADER = "x-loci-client"
SECRET_HEADER = "x-loci-client-secret"
LEASE_HEADER = "x-loci-lease"
_NO_SECRET = "0" * 64


@dataclass(frozen=True)
class ClientIdentity:
    name: str
    known: bool
    interactive: bool
    rw: bool
    cap_day: Optional[Decimal]
    notes: tuple[str, ...] = ()


def _header(headers: Mapping[str, Any], name: str) -> str:
    value = headers.get(name)
    return value.strip() if isinstance(value, str) else ""


def identify(headers: Mapping[str, Any], clients: Mapping[str, ClientEntry], anonymous_cap: Decimal) -> ClientIdentity:
    """The caller's identity. `headers` keys must be lower case."""
    claimed = _header(headers, CLIENT_HEADER)
    anonymous = ClientIdentity(ANONYMOUS, False, False, False, anonymous_cap)
    if not claimed:
        return anonymous
    entry = clients.get(claimed) if claimed != ANONYMOUS else None
    secret = _header(headers, SECRET_HEADER)
    presented = hashlib.sha256(secret.encode("utf-8")).hexdigest()
    expected = entry.secret_sha256 if entry is not None else _NO_SECRET
    matches = hmac.compare_digest(presented, expected)      # always computed, so a wrong name costs the same time
    if entry is None or not secret or not matches:
        return ClientIdentity(ANONYMOUS, False, False, False, anonymous_cap, ("client_unknown",))
    return ClientIdentity(entry.name, True, entry.interactive, entry.rw, entry.cap_day)


# --- attestation for downstream callbacks ---------------------------------------------------------
# The governor writes `loci_client` into the request metadata, but so can any caller (the body is the
# caller's). A downstream callback (router, ledger) must only believe a `loci_client` the governor resolved:
# the governor records the name against the random `loci_governor_id` it issues for the call, in this
# process, and `attested_client` answers from that record. No governor in the chain, or an id the governor
# never issued, gives None.
_ATTESTED_MAX = 8192
_ATTESTED: "OrderedDict[str, str]" = OrderedDict()
_ATTESTED_LOCK = threading.Lock()


def attest(governor_id: str, client: str) -> None:
    """Record the client the governor resolved for the call it tagged `governor_id` (bounded, oldest dropped)."""
    if not governor_id:
        return
    with _ATTESTED_LOCK:
        _ATTESTED[governor_id] = client
        _ATTESTED.move_to_end(governor_id)
        while len(_ATTESTED) > _ATTESTED_MAX:
            _ATTESTED.popitem(last=False)


def attested_client(metadata: Any) -> Optional[str]:
    """The client the governor resolved for this call (possibly "anonymous"), or None when it did not."""
    governor_id = metadata.get("loci_governor_id") if isinstance(metadata, Mapping) else None
    if not isinstance(governor_id, str) or not governor_id:
        return None
    with _ATTESTED_LOCK:
        client = _ATTESTED.get(governor_id)
        if client is not None:
            _ATTESTED.move_to_end(governor_id)       # least recently used goes first; a read keeps it in flight
        return client


def forget(governor_id: str) -> None:
    """Drop the record of a call the governor refused after attesting it."""
    with _ATTESTED_LOCK:
        _ATTESTED.pop(governor_id, None)
