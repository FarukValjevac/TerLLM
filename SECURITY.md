# Security policy

## Reporting a vulnerability

Report it privately: open the repository's **Security** tab and choose **Report a vulnerability**
([direct link](https://github.com/FarukValjevac/TerLLM/security/advisories/new)). Please do not open a public issue
for it.

Include what you found, the TerLLM version and the steps that trigger it. Never include a real API key. You will get a
first answer within a week.

## What counts

TerLLM handles API keys and sends prompts to LLM providers. Problems in those areas count, for example:

- a key that shows up in output, an error message, a log, the state file or the config file;
- a request sent to a host other than the configured provider;
- `terllm serve` reachable from outside `127.0.0.1`, or usable without its token;
- a provider response that makes TerLLM run code or write unexpected files.

TerLLM is a proof of concept. Until 1.0, fixes go only into the latest version.
