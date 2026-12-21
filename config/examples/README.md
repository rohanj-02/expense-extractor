# Example configuration

Copy what you need into `config/` and drop the `.example` part of the name. The real files
are git-ignored, because they hold personal identifiers (account IDs, card tails,
passwords, place names).

| File | Used by | What it holds |
|---|---|---|
| `accounts.example.yaml` | extract, pipeline, commit | Your accounts: the Money Manager account UID, the text that identifies each account's statement, card tails for transfer linking, CSV column maps |
| `rules.example.yaml` | categorizer (rules tier) | Generalizable regex → category rules. Bump `version` to invalidate the LLM cache |
| `transfer_rules.example.yaml` | transfer routing | Descriptors that move money between your own accounts |
| `merchant_aliases.example.yaml` | categorizer (alias tier) | Cryptic tokens you vouch for, e.g. a payment-gateway prefix |
| `secrets.example.yaml` | PDF decryption | Statement PDF passwords |
| `label_canonicalization.example.yaml` | golden | Optional: relabel history to your current category convention |
| `non_merchant_tokens.example.txt` | merchant memory | Optional: place names and first names that are not merchants |

`demo/synth.py` writes a complete, working set of these for the synthetic demo world.
