# Lichess opening corpus provenance

The bundled `all.tsv` is the generated distribution from
[`lichess-org/chess-openings`](https://github.com/lichess-org/chess-openings)
at commit `4b8622759e7ae6f93f011cc6c83a3823401ab45e`.

- Corpus version: `lichess-chess-openings@4b8622759e7ae6f93f011cc6c83a3823401ab45e`
- `all.tsv` SHA-256: `a91978578a76fc52e2aab69f333608a9195eefc70ca5c8fc66a8bd999a4f73c1`
- Records: 3,810 plus one header row
- Generator: upstream `bin/gen.py` at the pinned commit
- Generator SHA-256: `323c90e60501f2ae55c7e28d76995036242421a921c67335d503c85d2fecf5e8`
- Generation dependency: `chess==1.11.2`
- License: CC0 1.0 Universal; exact upstream text is preserved in `COPYING.txt`
- `COPYING.txt` SHA-256: `a2010f343487d3f7618affe54f789f5487602331c0a8d03f49e9a7c547cf0499`

The five source TSV files at that commit had these SHA-256 digests before
generation:

- `a.tsv`: `41722fa3d44f294357326fe2ca1b956d9e56490b30efcfa68db61114c9df7e10`
- `b.tsv`: `310f0997d5a26ac6c9abfabac028e47e78f24356a6ba322cfffbf8f5a3f88d25`
- `c.tsv`: `b2e64f32e42e6418b327d03a55af65f3a18e762f7cbc0efffc7e9d1ed3aa7343`
- `d.tsv`: `58cad40b886bd499717eabcce281d4bfcf00eeadbdc00552f42042cf4aac50d2`
- `e.tsv`: `f1f8494f488f660e284f23527d5acfbeccdbbc3acc76e74f05d125f39d2f8a74`

This snapshot is immutable input evidence. Updating it requires a new pinned
upstream commit, new hashes, and a new opening-corpus identity; it must not be
silently replaced in place.
