# All joint arrays follow joints.name. The header uses the ROS publication clock.
sensor_msgs/JointState joints
# Host-side age bound at publication, in seconds. 1e9 denotes unknown age.
float64[12] age_seconds
uint64[12] generation
uint8[12] status
# Bit N means error code N was seen since the preceding driver publication.
uint16[12] fault_mask
uint64[12] fault_events
# Per-port order is [left, right]. Counters are cumulative for this driver instance.
int32[2] pending_bytes
bool[2] backlog
uint64[2] frames
uint64[2] discarded_bytes
uint64[2] budget_hits
uint64[2] io_errors
