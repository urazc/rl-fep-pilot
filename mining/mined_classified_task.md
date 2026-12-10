## The task

Each item is a closed GitHub issue or merged pull request from an RL library (Stable-Baselines3, Gymnasium, CleanRL, RLlib): title, labels and the first 600 characters of its text. We are looking for real software faults in the pipeline between environment and policy: how observations are processed before the network (normalisation, frame stacking, wrappers, preprocessing, dtype), how network outputs become applied actions (clipping, rescaling, decoding), and how rewards/returns/episode statistics are accounted.

real_bug: yes = a defect in the library's code (wrong values or behaviour) that was or would be fixed; no = a question, usage mistake by the user, feature request, documentation, installation, typing, test or CI issue; unclear = cannot tell from the text.
stage: observation = observation processing before the network; action = conversion from network output to applied action; return = reward, return or episode-statistics accounting; other = a real bug elsewhere (replay buffer, training loop, logging of other things, export); none = not a bug.
silent: yes = produced wrong values or behaviour without raising an error; no = raised an error or crashed; unclear.
return_changed: yes = the bug would change the episode return or reward statistics that a developer would look at; no = it would not; unclear.
scope: deployment = would affect running an already trained agent (e.g. predict, evaluation, export, loading a saved pipeline) but not its training; both = would affect training and running; training = affects only training (e.g. replay buffer, gradient, rollout bookkeeping); unclear.
Hard cases: if the text is cut off, judge from title and what is shown and prefer unclear over guessing. A user's misconfiguration that the maintainers answered but did not fix is real_bug=no. Loading or exporting a saved model or VecNormalize wrongly in the library's own code counts as scope=deployment.

## The fields

- "real_bug": one of "yes", "no", "unclear"
- "stage": one of "observation", "action", "return", "other", "none"
- "silent": one of "yes", "no", "unclear"
- "return_changed": one of "yes", "no", "unclear"
- "scope": one of "deployment", "both", "training", "unclear"
- "quote": four to ten words in a row, copied from the item, on which the answer rests; null where it rests on something that the item leaves out
