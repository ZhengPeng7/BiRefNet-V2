def check_state_dict(state_dict: dict, unwanted_prefixes: list[str] = ['module.', '_orig_mod.']) -> dict:
    for k in list(state_dict):
        prefix_length = 0
        for unwanted_prefix in unwanted_prefixes:
            if k[prefix_length:].startswith(unwanted_prefix):
                prefix_length += len(unwanted_prefix)
        if prefix_length:
            state_dict[k[prefix_length:]] = state_dict.pop(k)
    return state_dict
