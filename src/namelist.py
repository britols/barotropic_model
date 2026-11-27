import ast
import re


def scalar(text):
    if text.lower() in (".true.", ".false."):
        return text.lower() == ".true."
    if text.startswith(("'", '"')):
        value = ast.literal_eval(text)
        if isinstance(value, str):
            return value
    if re.fullmatch(r"[+-]?\d+", text):
        return int(text)
    return float(text.lower().replace("d", "e"))


def read_namelist(path):
    groups = {}
    group = None
    for number, line in enumerate(path.read_text().splitlines(), 1):
        # Preserve exclamation marks inside quoted paths or names.
        line = re.sub(r"""('[^']*'|"[^"]*")|!.*""", lambda m: m.group(1) or "", line).strip()
        if not line:
            continue
        try:
            if group is None and re.fullmatch(r"&[a-zA-Z]\w*", line):
                name = line[1:].lower()
                if name in groups:
                    raise ValueError("duplicate group")
                groups[name] = group = {}
            elif line == "/" and group is not None:
                group = None
            elif group is not None:
                key, value = line.split("=", 1)
                key = key.strip().lower()
                if not key.isidentifier() or key in group:
                    raise ValueError("invalid or duplicate parameter")
                group[key] = scalar(value.strip().removesuffix(",").strip())
            else:
                raise ValueError("expected a group")
        except (ValueError, SyntaxError) as error:
            raise ValueError(f"{path}:{number}: {line} ({error})") from error
    if group is not None:
        raise ValueError(f"{path}: missing final /")
    return groups


def validate_case(config):
    """Catch spelling errors in case settings before starting the integration."""
    required = {
        "run": "steps timestep_s output_every_steps seed robert_filter",
        "grid": "truncation radius_m rotation_rate_s",
        "vorticity": "retain_eddy_eddy_terms friction_days",
        "advection_diffusion": "background_flow_advects_theta relaxation_days",
        "diffusion": "laplacian_power truncation_efolding_days",
        "topography": "enabled elevation_file layer_depth_m smoothing land_only ramp_days",
    }
    named = {"background", "theta_equilibrium", "forcing"}
    groups = set(required) | named
    if set(config) != groups:
        raise ValueError(f"Missing or unexpected namelist groups: {sorted(groups ^ set(config))}")
    for group, fields in required.items():
        difference = set(fields.split()) ^ set(config[group])
        if difference:
            raise ValueError(f"&{group}: missing or unexpected parameters: {sorted(difference)}")
    for group in named:
        if not isinstance(config[group].get("name"), str):
            raise ValueError(f"&{group} needs a quoted name")
    for group, fields in [("topography", ("enabled", "land_only")),
                          ("vorticity", ("retain_eddy_eddy_terms",)),
                          ("advection_diffusion", ("background_flow_advects_theta",))]:
        for key in fields:
            if type(config[group][key]) is not bool:
                raise ValueError(f"&{group}: {key} must be .true. or .false.")
    for group, field in [("grid", "truncation"), ("run", "steps"),
                         ("run", "output_every_steps"), ("diffusion", "laplacian_power")]:
        value = config[group][field]
        if type(value) is not int or value < 1:
            raise ValueError(f"&{group}: {field} must be a positive integer")
    for group, field in [("run", "timestep_s"), ("grid", "radius_m"),
                         ("vorticity", "friction_days"), ("advection_diffusion", "relaxation_days"),
                         ("topography", "layer_depth_m"), ("diffusion", "truncation_efolding_days")]:
        if config[group][field] <= 0:
            raise ValueError(f"&{group}: {field} must be positive")
