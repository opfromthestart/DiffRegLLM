def run_rollout(env, inference_engine, max_steps=500):
    obs = env.reset()
    initial_prompt = obs
    response = ""
    trace = []

    for step_num in range(max_steps):
        if env.queries_used >= env.max_queries:
            action = "submit timeout"
            obs, reward, done = env.step(action)
            response += f"\n{action}"
            trace.append({
                "step": step_num,
                "action": action,
                "response": action,
                "observation": obs,
            })
            break

        prompt = f"{obs}\n\nCurrent state:\n{env.render()}\n\nResponse so far: {response}\n\nWhat next?"

        gen_result = inference_engine.generate(prompt)
        if not gen_result.strip():
            continue

        lines = gen_result.strip().split("\n")
        action = None
        for line in lines:
            line = line.strip()
            if line.lower().startswith("reveal") or line.lower().startswith("submit") or line.lower().startswith("flag"):
                action = line
                break
        if action is None:
            action = lines[-1] if lines else ""

        obs, reward, done = env.step(action)
        response += f"\n{gen_result}"

        trace.append({
            "step": step_num,
            "action": action,
            "response": gen_result,
            "observation": obs,
        })

        if done:
            break

    answer = env.final_answer or response
    is_correct = env.verify(answer) if env.final_answer else False
    final_reward = 1.0 if is_correct else 0.0

    return {
        "answer": answer,
        "reward": final_reward,
        "trace": trace,
        "queries_used": env.queries_used,
        "initial_prompt": initial_prompt,
    }
