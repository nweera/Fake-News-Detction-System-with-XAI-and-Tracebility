from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from dotenv import dotenv_values
from web3 import Web3

_ENV = dotenv_values(Path(__file__).parent / "Blockchain" / "alastria-deployContract" / ".env")

_RPC_URL          = _ENV["RPC_URL"]
_PRIVATE_KEY      = _ENV["PRIVATE_KEY"]
_CONTRACT_ADDRESS = Web3.to_checksum_address(_ENV["CONTRACT_ADDRESS"])
_CHAIN_ID         = int(_ENV["CHAIN_ID"])

_ABI = [
    {
        "inputs": [{"internalType": "string", "name": "_nuevoDato", "type": "string"}],
        "name": "guardarDato",
        "outputs": [],
        "stateMutability": "nonpayable",
        "type": "function",
    }
]

_w3: Web3 | None = None
_contract = None


def _get_web3():
    global _w3, _contract
    if _w3 is None:
        _w3 = Web3(Web3.HTTPProvider(_RPC_URL))
        _contract = _w3.eth.contract(address=_CONTRACT_ADDRESS, abi=_ABI)
    return _w3, _contract


def hash_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def log_artifact(artifact: dict) -> dict:
    w3, contract = _get_web3()

    statement_hash = hashlib.sha256(
        (artifact.get("statement_text") or "").encode()
    ).hexdigest()

    top3 = [tok for tok, _ in (artifact.get("top_features") or [])[:3]]
    payload = json.dumps({
        "statement_hash": statement_hash,
        "label":          artifact.get("label"),
        "confidence":     round(float(artifact.get("confidence") or 0), 4),
        "top_features":   top3,
        "model_hash":     (artifact.get("model_hash") or "")[:16],
        "timestamp":      datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }, separators=(",", ":"))

    account = w3.eth.account.from_key(_PRIVATE_KEY)
    nonce   = w3.eth.get_transaction_count(account.address)

    tx = contract.functions.guardarDato(payload).build_transaction({
        "chainId":  _CHAIN_ID,
        "from":     account.address,
        "nonce":    nonce,
        "gas":      200_000,
        "gasPrice": 0,
    })

    signed  = account.sign_transaction(tx)
    tx_hash = w3.eth.send_raw_transaction(signed.raw_transaction)
    receipt = w3.eth.wait_for_transaction_receipt(tx_hash)

    return {
        "tx_hash":        "0x" + receipt.transactionHash.hex(),
        "statement_hash": statement_hash,
        "block_number":   receipt.blockNumber,
        "already_logged": False,
    }
