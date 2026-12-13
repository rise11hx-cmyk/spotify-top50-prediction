# Contributing

This is a research release. The most useful contributions are reproduction reports, documentation fixes and small, testable code changes.

## Reproduction problems

Open an issue with the reproduction template. Include:

- OS and Python version.
- The exact command.
- The full output, including the last 30 lines.
- Whether `python repro/check_publication.py --manifest` passes before your command.

Do not open a public issue for a security problem; use the process in [SECURITY.md](SECURITY.md).

## Pull requests

- One behaviour per pull request.
- Keep `python repro/check_publication.py --manifest` green.
- Add or update a test when behaviour changes.
- Do not edit `README.md`: it is byte-pinned in `FILE_MANIFEST.json`. Put release metadata in `docs/MAINTENANCE.md`, or update the manifest in the same pull request and say so explicitly.
- Do not add chart data, model checkpoints or large binaries. Link to the authorised source instead.
- Dependency pins in `requirements.txt` and `Bonus/requirements.txt` are frozen: a bump changes numerical results and needs a full reproduction run plus a new release, not an automated update.

## License

By contributing code or documentation you agree that it is licensed under the repository's MIT license. Upstream data and model weights keep their own terms; see [NOTICE.md](NOTICE.md).
