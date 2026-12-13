# Security policy

## Reporting

Do not open a public issue for a suspected vulnerability.

Use GitHub's private vulnerability reporting for this repository:

<https://github.com/rise11hx-cmyk/spotify-top50-prediction/security/advisories/new>

Include the affected file or command, the impact, and a minimal reproduction. If the report involves a credential, do not paste the secret; describe where it is stored.

## Scope

This repository ships research code, aggregate data and documentation. It does not run a public service. Reports about the following are in scope:

- Code execution or path traversal in the reproduction scripts.
- Unsafe deserialisation of a shipped artifact.
- A committed secret or personal datum.
- A dependency with a known exploited vulnerability reachable from the documented commands.

## Response

This is an unfunded research release. Reports are acknowledged on a best-effort basis; there is no SLA. Confirmed issues are fixed on a branch and released as a new tag without rewriting `v1.0.0`.
