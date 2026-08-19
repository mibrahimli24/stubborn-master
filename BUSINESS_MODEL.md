# Stubborn Master - Business Model

## Product

Stubborn Master is a local-first AI mastering assistant for independent artists, producers, and small labels. Its useful wedge is not claiming to replace a mastering engineer; it gives users a fast, explainable first pass with before/after metrics, expert routing, reference matching, and downloadable formats.

## Target Customers

- Independent artists releasing singles and EPs
- Bedroom producers who need a reliable pre-release master
- Small labels processing multiple demos or releases
- Content creators who need consistent loudness across a catalog
- DAW users who want a remote mastering API

## Monetization

### Free

- 3 masters per month
- Basic auto routing
- Metrics and preview
- Limited export formats

### Pro - suggested $9 to $15/month

- Higher or unlimited usage
- Reference matching
- Custom blends and presets
- Full lossless exports
- Batch processing
- Feedback/history retention

### Studio - suggested $39 to $79/month

- Team or label workspaces
- Remote API/DAW access
- Priority processing
- Shared presets and history
- Admin analytics
- Support and release consistency reports

Prices should be validated with user interviews and competitor research before enabling live Stripe checkout.

## Differentiation

1. Explainable output: users see loudness, headroom, crest factor, routing, and band activity.
2. Reference matching: users can aim at a finished tonal balance without copying an artist identity.
3. Style families: production profiles cover practical directions such as warm hip-hop, ambient, lo-fi, cinematic, indie rock, neo-soul, and drum and bass.
4. Local-first workflow: useful for privacy-sensitive demos and fast iteration.
5. API path: the same engine can serve a DAW or label batch workflow.

## Product Risks

- The current training set is only 45 tracks.
- Targets are engineered curves, not a large paired human-mastered corpus.
- Automated mastering quality must be evaluated with human listening tests, not only routing accuracy.
- Stripe, email delivery, multi-user database deployment, abuse prevention, and retention policies are still required for a public SaaS launch.

## Launch Sequence

1. Run a private beta with 10 to 20 producers.
2. Collect blind A/B ratings against the current model and human references.
3. Keep only improvements that raise preference scores without clipping or loudness regressions.
4. Add a real validation set split by artist and source, not random clips.
5. Deploy behind HTTPS with a managed database and object storage.
6. Enable Stripe only after quotas, webhooks, refunds, and subscription state transitions are tested.