# Operations Handbook

## Release process

Deploy to the canary cohort, observe metrics for 30 minutes, and expand rollout after the checks pass.

## Rollback

Rollback is mandatory when the error rate exceeds 2% for five consecutive minutes.

## Cohorts

The canary cohort receives 10% of production traffic.

## Glossary

A canary is an initial release to a small cohort used to catch problems before broad rollout.
