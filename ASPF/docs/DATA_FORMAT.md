# Observations and route configuration

Supply a CSV with run, time (timestamp), rsrp (dBm), position (metres on the track axis), speed (m/s nonnegative), and pci. The loader groups by run, bins at 1 s, filters RSRP, and forward-fills position and speed by at most two seconds. A separate user-provided converter can map measured offsets to track positions using aspf.preprocessing.route_position.

Provide JSON with bounds [lower, upper] in metres, direction (+1 or -1), core (three reference identifiers), and evaluate (evaluation identifiers). Training can use an explicit reference array. The CLI selects IMM process noise unless imm_noise is explicitly supplied. Use separate routes/directions as required. The synthetic command emits an example protocol file.

The predict entry point uses only observations through the issue time. Training and evaluation form H10/H20/H30 targets by indexing future observations only as labels. Common issues require supported map endpoints and a valid recent residual median. Unsupported issues are absent from these common-support outputs.
