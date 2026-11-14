# The crossings of events.py's output, each with the state of the traffic light on
# its frame and the plate of its vehicle.
#
# Only the first crossing of a vehicle "in", past the stop line, counts: crossing it
# back, or again, is no new violation, and comes mostly from the plate of another
# vehicle seen in its box.
#
# A crossing is written $wait seconds of video after it, so that its vehicle's plate
# can be read on the frames around it: the plate is the text with the highest total
# score among the reads of the plates attached to the vehicle so far (vpipe-track
# --attach), or null. A plate attached to no vehicle is its own.
#
#   ... | vpipe-sink | ./events.py stop.toml | jq -n -c --argjson wait 2 -f crossings.jq

def report($reads):
  (.context["traffic light"][0].state // "none") as $light
  | ($reads[.track_id | tostring] // {} | to_entries | max_by(.value)) as $best
  | {at_s: ((.pts_ns // 0) / 1e9), track_id, class, line, direction,
     light: $light, red: ($light | split(",") | index("red") != null),
     plate: $best.key};

foreach (inputs, {end: true}) as $line ({reads: {}, waiting: [], crossed: {}, out: []};
  if $line.end then
    .out = .waiting | .waiting = []
  elif $line.memory then
    reduce ($line.detections[]?
      | select(.track_id != null and .attributes.text))
      as $plate (.;
      .reads[$plate.parent_track_id // $plate.track_id | tostring][$plate.attributes.text]
        += $plate.attributes.text_score)
    | .out = [.waiting[] | select(.pts_ns + $wait * 1e9 <= $line.pts_ns)]
    | .waiting -= .out
  elif $line.event == "line_cross" and $line.direction == "in"
      and (.crossed[$line.track_id | tostring] | not) then
    .waiting += [$line] | .crossed[$line.track_id | tostring] = true | .out = []
  else .out = [] end;
  .reads as $reads | .out[] | report($reads))
