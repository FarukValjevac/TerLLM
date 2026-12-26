# Changelog

## [0.8.3](https://github.com/FarukValjevac/TerLLM/compare/v0.8.2...v0.8.3) (2026-12-26)


### Documentation

* post reviews as pull request reviews ([#184](https://github.com/FarukValjevac/TerLLM/issues/184)) ([4dcad0a](https://github.com/FarukValjevac/TerLLM/commit/4dcad0ac0e085cceb56724d4c7f86157595ef479)), closes [#183](https://github.com/FarukValjevac/TerLLM/issues/183)

## [0.8.2](https://github.com/FarukValjevac/TerLLM/compare/v0.8.1...v0.8.2) (2026-12-24)


### Documentation

* let agents merge a reviewed release pull request ([#175](https://github.com/FarukValjevac/TerLLM/issues/175)) ([f3c5a18](https://github.com/FarukValjevac/TerLLM/commit/f3c5a189b3d18bba398d40fefc0a2b30ac9b95bd))

## [0.8.1](https://github.com/FarukValjevac/TerLLM/compare/v0.8.0...v0.8.1) (2026-12-24)


### Documentation

* let reviewed releases go out without the maintainer ([#166](https://github.com/FarukValjevac/TerLLM/issues/166)) ([ceea9be](https://github.com/FarukValjevac/TerLLM/commit/ceea9becdcce3f19b96247e23146e15841b1c48b)), closes [#165](https://github.com/FarukValjevac/TerLLM/issues/165)

## [0.8.0](https://github.com/FarukValjevac/TerLLM/compare/v0.7.0...v0.8.0) (2026-12-24)


### Features

* try paid models from the config after every free one ([#161](https://github.com/FarukValjevac/TerLLM/issues/161)) ([e52eb8e](https://github.com/FarukValjevac/TerLLM/commit/e52eb8e253deae973c7ee45b5f490dca11b13628))

## [0.7.0](https://github.com/FarukValjevac/TerLLM/compare/v0.6.4...v0.7.0) (2026-12-24)


### Features

* answer at the model call limit; 30 calls in the session ([#162](https://github.com/FarukValjevac/TerLLM/issues/162)) ([b8e0673](https://github.com/FarukValjevac/TerLLM/commit/b8e0673ff867cd67e84d2287bd1b4c0dcfc73e65))

## [0.6.4](https://github.com/FarukValjevac/TerLLM/compare/v0.6.3...v0.6.4) (2026-12-23)


### Bug Fixes

* install tzdata on native Windows ([#157](https://github.com/FarukValjevac/TerLLM/issues/157)) ([21fb86c](https://github.com/FarukValjevac/TerLLM/commit/21fb86cca30a9572ea78b4d241f0deafc8a5d1d2))

## [0.6.3](https://github.com/FarukValjevac/TerLLM/compare/v0.6.2...v0.6.3) (2026-12-23)


### Documentation

* say how the repository was built over time ([#156](https://github.com/FarukValjevac/TerLLM/issues/156)) ([41eebd2](https://github.com/FarukValjevac/TerLLM/commit/41eebd2d48638275033f4e79c10bad5e7b6a47a4))
* say that Windows is not supported ([#153](https://github.com/FarukValjevac/TerLLM/issues/153)) ([ba49557](https://github.com/FarukValjevac/TerLLM/commit/ba4955708799703ec4bd08669e29c09d27f69f46))

## [0.6.2](https://github.com/FarukValjevac/TerLLM/compare/v0.6.1...v0.6.2) (2026-12-23)


### Bug Fixes

* build Homebrew bottles on Apple silicon and Linux only ([#149](https://github.com/FarukValjevac/TerLLM/issues/149)) ([79d1535](https://github.com/FarukValjevac/TerLLM/commit/79d1535fca41bd04702472c7831189b0da64666f))

## [0.6.1](https://github.com/FarukValjevac/TerLLM/compare/v0.6.0...v0.6.1) (2026-12-23)


### Bug Fixes

* run the live tests on every default model of a provider ([#146](https://github.com/FarukValjevac/TerLLM/issues/146)) ([b089f16](https://github.com/FarukValjevac/TerLLM/commit/b089f1632b117deb1ecd710670a301edd4addeed))

## [0.6.0](https://github.com/FarukValjevac/TerLLM/compare/v0.5.0...v0.6.0) (2026-12-23)


### Features

* fail over only before the first streamed chunk ([#126](https://github.com/FarukValjevac/TerLLM/issues/126)) ([6e02ea6](https://github.com/FarukValjevac/TerLLM/commit/6e02ea6063f6a7a0ceaee8e8a624b939ae571fa7))
* hand a part of the work to a read-only subagent with task ([#139](https://github.com/FarukValjevac/TerLLM/issues/139)) ([4e1f04c](https://github.com/FarukValjevac/TerLLM/commit/4e1f04c6f6b42673b8d36499b144c658376d66ae))
* keep the session's conversation in SQLite and resume it per folder ([#128](https://github.com/FarukValjevac/TerLLM/issues/128)) ([ede85cc](https://github.com/FarukValjevac/TerLLM/commit/ede85cc8fb372cc4300b990650d3c9c995d9e744))
* let subagents in the session change files behind its approvals ([#140](https://github.com/FarukValjevac/TerLLM/issues/140)) ([450d16e](https://github.com/FarukValjevac/TerLLM/commit/450d16e0c367f836c804ce7fa3cf2add34bf9bff))
* prune cleared conversations older than 30 days when the session starts ([#135](https://github.com/FarukValjevac/TerLLM/issues/135)) ([726e488](https://github.com/FarukValjevac/TerLLM/commit/726e488978214110b1c54bc4a138ad15d6506045))
* score models on coding tasks with a manual evals runner ([#134](https://github.com/FarukValjevac/TerLLM/issues/134)) ([f6f44a6](https://github.com/FarukValjevac/TerLLM/commit/f6f44a614e3d196709433c9a6a99555ce139fd8b))
* serve OpenAI-style chat completions on localhost with failover ([#129](https://github.com/FarukValjevac/TerLLM/issues/129)) ([5423116](https://github.com/FarukValjevac/TerLLM/commit/54231168c9f0bfd95ca00e446743f918be29369e))
* set the default model order from the eval results ([#136](https://github.com/FarukValjevac/TerLLM/issues/136)) ([88b2b54](https://github.com/FarukValjevac/TerLLM/commit/88b2b54121cf3145cabf5b35b4dcfe64d42c7601))
* stream the answer into the session ([#120](https://github.com/FarukValjevac/TerLLM/issues/120)) ([9348fe0](https://github.com/FarukValjevac/TerLLM/commit/9348fe041731428d0025d03d4c69d88e66b0d303))


### Bug Fixes

* hide keys in live test failures and refuse a broken key paste ([#142](https://github.com/FarukValjevac/TerLLM/issues/142)) ([63e05fe](https://github.com/FarukValjevac/TerLLM/commit/63e05fe9fdda05c2ead38ee7df47bf05a5ea7007))
* redact keys before the session's conversation is stored ([#133](https://github.com/FarukValjevac/TerLLM/issues/133)) ([9b2d658](https://github.com/FarukValjevac/TerLLM/commit/9b2d658bbb6317d48300c82db8899b0ef5bef107))
* send Gemini thought signatures back on each tool call ([#144](https://github.com/FarukValjevac/TerLLM/issues/144)) ([66b5b9c](https://github.com/FarukValjevac/TerLLM/commit/66b5b9cd9c1aa51cbff24f4028d93d3719838dad))

## [0.5.0](https://github.com/FarukValjevac/TerLLM/compare/v0.4.1...v0.5.0) (2026-12-22)


### Features

* summarize older session turns before context overflow ([#114](https://github.com/FarukValjevac/TerLLM/issues/114)) ([8dbf3a9](https://github.com/FarukValjevac/TerLLM/commit/8dbf3a95ab70c65b0e719b9670bb3620537906c1))

## [0.4.1](https://github.com/FarukValjevac/TerLLM/compare/v0.4.0...v0.4.1) (2026-12-20)


### Bug Fixes

* send the system message as one string ([#111](https://github.com/FarukValjevac/TerLLM/issues/111)) ([86444ca](https://github.com/FarukValjevac/TerLLM/commit/86444ca6b5b005bc947028ec1b1e5bf072ac563e))

## [0.4.0](https://github.com/FarukValjevac/TerLLM/compare/v0.3.0...v0.4.0) (2026-12-20)


### Features

* add pyright type checking to CI ([#109](https://github.com/FarukValjevac/TerLLM/issues/109)) ([73772c8](https://github.com/FarukValjevac/TerLLM/commit/73772c8d8d2e40eb555df94af4d85d323fd8be49))


### Bug Fixes

* **session:** escape control characters in printed answers ([#108](https://github.com/FarukValjevac/TerLLM/issues/108)) ([e9842fc](https://github.com/FarukValjevac/TerLLM/commit/e9842fc18b85e266bdb47ec3becfd057ee19f6e8))

## [0.3.0](https://github.com/FarukValjevac/TerLLM/compare/v0.2.0...v0.3.0) (2026-12-16)


### Features

* add edit and shell tools behind approval ([#88](https://github.com/FarukValjevac/TerLLM/issues/88)) ([c6910a7](https://github.com/FarukValjevac/TerLLM/commit/c6910a7e223b0a03a5ac61199d5114eab5743dd3))
* add read and search tools confined to the working folder ([#82](https://github.com/FarukValjevac/TerLLM/issues/82)) ([20c114b](https://github.com/FarukValjevac/TerLLM/commit/20c114b5037e6ba5991873b71a62e0906fddcc51))
* add slash commands to the session, with /model to pick or pin a model ([#86](https://github.com/FarukValjevac/TerLLM/issues/86)) ([c660d18](https://github.com/FarukValjevac/TerLLM/commit/c660d189aaa964c62a6c26cf77aae48af8213046))
* add the terllm ask command ([#70](https://github.com/FarukValjevac/TerLLM/issues/70)) ([af6e99d](https://github.com/FarukValjevac/TerLLM/commit/af6e99d1f84078121c18fce33f89eb442a25da8d))
* add the terllm models command ([#74](https://github.com/FarukValjevac/TerLLM/issues/74)) ([c9a63d3](https://github.com/FarukValjevac/TerLLM/commit/c9a63d3667e9b4cf7868ad3ec111d369aa482ff9))
* add the terllm status command ([#73](https://github.com/FarukValjevac/TerLLM/issues/73)) ([6f96dc6](https://github.com/FarukValjevac/TerLLM/commit/6f96dc6fb84269181bcb35bf4dddb6d7cd732c4d))
* ask for approvals in the interactive session ([#90](https://github.com/FarukValjevac/TerLLM/issues/90)) ([b57590d](https://github.com/FarukValjevac/TerLLM/commit/b57590d44bc2f072104896a0cb7b542d2c8d7f80))
* build a ChatOpenAI per provider model ([#66](https://github.com/FarukValjevac/TerLLM/issues/66)) ([15de2e5](https://github.com/FarukValjevac/TerLLM/commit/15de2e5e58dbf967b8c09fc0c14b711408cf4802))
* give the agent its folder tools, call limits and a line per tool call ([#85](https://github.com/FarukValjevac/TerLLM/issues/85)) ([1481e90](https://github.com/FarukValjevac/TerLLM/commit/1481e90aeca5e7ec26abbf88b8031a91938a9b34))
* keep cooldowns and usage in a state file ([#65](https://github.com/FarukValjevac/TerLLM/issues/65)) ([4d42df4](https://github.com/FarukValjevac/TerLLM/commit/4d42df4ce77780e12b41fbb5ff9382f7f6afcff7))
* show the agent's plan as a to-do list ([#89](https://github.com/FarukValjevac/TerLLM/issues/89)) ([735a26f](https://github.com/FarukValjevac/TerLLM/commit/735a26f7a4659dbd90070f39a863d5c7f61d1462))
* show the model in use and which model answered ([#87](https://github.com/FarukValjevac/TerLLM/issues/87)) ([bfccae8](https://github.com/FarukValjevac/TerLLM/commit/bfccae8ff752e60aa3874491cd1d80b87c9c7fcb))
* start an interactive session that remembers the conversation ([#83](https://github.com/FarukValjevac/TerLLM/issues/83)) ([b8a3573](https://github.com/FarukValjevac/TerLLM/commit/b8a3573d7279252812d4ebaf5a3b8313d2736f56))


### Bug Fixes

* escape control characters in everything TerLLM shows besides answers ([#92](https://github.com/FarukValjevac/TerLLM/issues/92)) ([2f3684b](https://github.com/FarukValjevac/TerLLM/commit/2f3684b36a34739dc0227c6c3f0b3d5d97c9686f))
* never double the period when notices are joined ([#72](https://github.com/FarukValjevac/TerLLM/issues/72)) ([7c7c8ae](https://github.com/FarukValjevac/TerLLM/commit/7c7c8ae23945ff160817520785c4ccfd92dd892c))
* treat an unreadable state file as empty ([#69](https://github.com/FarukValjevac/TerLLM/issues/69)) ([db284a3](https://github.com/FarukValjevac/TerLLM/commit/db284a3f3ca86917298daa4d76d5543eb325ac54))


### Documentation

* plan the interactive session (US-09) and build v2's approvals on it ([#79](https://github.com/FarukValjevac/TerLLM/issues/79)) ([3f6c264](https://github.com/FarukValjevac/TerLLM/commit/3f6c2640a71f8bff7b090cdac87978e2626a215c))
* present TerLLM as a proof of concept rather than a team project ([#63](https://github.com/FarukValjevac/TerLLM/issues/63)) ([7468ac9](https://github.com/FarukValjevac/TerLLM/commit/7468ac90ad731ef6ad9929b16bf939f38928ade5))

## [0.2.0](https://github.com/FarukValjevac/TerLLM/compare/v0.1.1...v0.2.0) (2026-12-14)


### Features

* cache the models.dev catalogue for a day ([#61](https://github.com/FarukValjevac/TerLLM/issues/61)) ([02bba5e](https://github.com/FarukValjevac/TerLLM/commit/02bba5e62962d58afd3097821c649293d068b661))
* classify provider failures into kinds with cooldowns ([#60](https://github.com/FarukValjevac/TerLLM/issues/60)) ([af920b5](https://github.com/FarukValjevac/TerLLM/commit/af920b58be25690dbf3a8ab06db9a4c3366860ca))
* load config.json and resolve the model priority list ([#57](https://github.com/FarukValjevac/TerLLM/issues/57)) ([425cca5](https://github.com/FarukValjevac/TerLLM/commit/425cca581f24e21b8a2554845a6235c4ad278533))
* parse rate-limit reset times from headers and bodies ([#59](https://github.com/FarukValjevac/TerLLM/issues/59)) ([095d775](https://github.com/FarukValjevac/TerLLM/commit/095d775ae948bc399a361320a822e2b98ada506a))
* redact keys in errors and prove no command leaks one ([#58](https://github.com/FarukValjevac/TerLLM/issues/58)) ([13d9a93](https://github.com/FarukValjevac/TerLLM/commit/13d9a93d6fa68593cca4399c47fa72cfea3f2463))
* store and read API keys in the OS keychain ([#55](https://github.com/FarukValjevac/TerLLM/issues/55)) ([327ffb7](https://github.com/FarukValjevac/TerLLM/commit/327ffb71a8caa8ebf849768dd678656933e12841))

## [0.1.1](https://github.com/FarukValjevac/TerLLM/compare/v0.1.0...v0.1.1) (2026-12-14)


### Documentation

* add a co-maintainer whose approval needs the lead maintainer's too ([#50](https://github.com/FarukValjevac/TerLLM/issues/50)) ([c54ed49](https://github.com/FarukValjevac/TerLLM/commit/c54ed49ee99c0fc43971ebdb593ae6a95457659c))
* undo the co-maintainer setup ([#54](https://github.com/FarukValjevac/TerLLM/issues/54)) ([2f1e6f1](https://github.com/FarukValjevac/TerLLM/commit/2f1e6f102574f7b3357fc9cf255f63fe72090549))

## 0.1.0 (2026-12-14)


### Features

* add the uv project with a terllm command ([#41](https://github.com/FarukValjevac/TerLLM/issues/41)) ([41f82f6](https://github.com/FarukValjevac/TerLLM/commit/41f82f6201f69cfe57d87c2654d2b06a15ef03c2))


### Bug Fixes

* accept the guardrail dispatch on release-please's real branch name ([#46](https://github.com/FarukValjevac/TerLLM/issues/46)) ([61e213d](https://github.com/FarukValjevac/TerLLM/commit/61e213d5f31997d66a186add84c24675f1ce05bf))


### Documentation

* add README, contributing guide, harness files and first plan ([472ea2e](https://github.com/FarukValjevac/TerLLM/commit/472ea2e14ca2884386b18a60e47098fbdf20ec79))
* add releases and Homebrew to the v1 plan ([#35](https://github.com/FarukValjevac/TerLLM/issues/35)) ([a6d6a49](https://github.com/FarukValjevac/TerLLM/commit/a6d6a49adf9da2a4b4707a6e22a44dc39f70631f))
* define the v1 goal, decisions and module map ([#22](https://github.com/FarukValjevac/TerLLM/issues/22)) ([3c448d4](https://github.com/FarukValjevac/TerLLM/commit/3c448d460c965358220e182b33eea37a306336b3))
* explain the maintainer only label ([#40](https://github.com/FarukValjevac/TerLLM/issues/40)) ([3839e0a](https://github.com/FarukValjevac/TerLLM/commit/3839e0adb1c7a62b259ad63600e8b4c052367aef))
* reframe TerLLM as a LangChain agent with two harnesses ([#37](https://github.com/FarukValjevac/TerLLM/issues/37)) ([d250139](https://github.com/FarukValjevac/TerLLM/commit/d250139d5c2dc14189aa572d52d8d7c03bb736b3))
