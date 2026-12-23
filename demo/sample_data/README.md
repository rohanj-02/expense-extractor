# Demo sample data

Everything in this folder is **synthetic**: invented bank, merchants, places and amounts. Card
numbers end in `0000`, email domains use the reserved `.example` TLD. It is regenerated,
byte for byte, by `python -m demo.synth`.

| File | What it shows |
|---|---|
| `statements/demo_card_2026-06.pdf` | A credit-card statement. Credits carry no Cr/Dr marker: they are printed in green, as some real issuers do. The parser reads the colour and reconciles its rows against the totals in the summary box. |
| `statements/demo_savings_2026-06.pdf` | A savings-account statement as a ruled table, read by the generic table parser. **Password-protected** like a real e-statement: the password is `demo1234`. It pays the card bill (a transfer, not an expense) and withdraws cash. |
| `emails/*.eml` | Transaction emails for the same month: an order with its resent copy and the bank's alert (one purchase, three emails), receipts, the card bill confirmation, a group booking that explains a cryptic UPI payment four days later (found by the agent), and a newsletter that must not become an expense. |

Upload either PDF in the sign-off UI (`make demo`, then "Upload a statement") to watch it
being parsed, matched and categorized.
