import mujoco 
import numpy as np 
from numpy.linalg import inv

model = mujoco.MjModel.from_xml_path("mujoco_menagerie/franka_emika_panda/scene.xml")
data = mujoco.MjData(model)
"""
link_list = []
for i in range(1, model.nbody): 
    parent = model.body(model.body_parentid[i]).name 
    print(model.body(i).name, "<-", parent,
          model.body_pos[i], model.body_quat[i], model.body_jntnum[i])
"""
"""
print("*"*10)
for i in range(1, model.nbody): 
    j = model.body_jntadr[i]
    if j>=0:
        print(model.body(i).name, j, model.jnt_axis[j], model.jnt_pos[j])
        # jnt_axis local joint axis (*, njnt, 3) 
        # jnt_pos local anchor position (*, njnt, 3)
        # body_jntadr start addr of joints; -1: no joints (nbody,) 

print("*"*10)
for i in range(1, model.nbody):
    j = model.body_jntadr[i]
    if j >= 0:
        print(model.body(i).name, j, model.jnt_axis[j])
"""
# check rotation directions
data = mujoco.MjData(model)# fresh data, q = 0

data.qpos[0] = np.pi/2
mujoco.mj_step(model, data)
print("rotation datalink1\n",data.body("link1").xmat.reshape(3, 3).round(3))   # body 2 is link2
print("rotation datalink2\n",data.body("link2").xmat.reshape(3, 3).round(3))   # body 2 is link2

print(data.body("link2").xquat)

def transform(pos, quat):
    T = np.eye(4)
    R = np.zeros(9) 
    mujoco.mju_quat2Mat(R, quat)
    T[:3, :3] = R.reshape(3, 3)
    T[:-1, -1] = pos
    return T


def joint_rotation(axis, angle): # doesn't shift anything
    quat = np.zeros(4)
    mujoco.mju_axisAngle2Quat(quat, axis, angle)
    return transform([0,0,0], quat=quat)

# example 
print("*"*20)
for joint in range(model.njnt):
    print(model.joint(joint).name, model.joint(joint).range)

q = [np.pi/2, np.pi/4, np.pi/2, np.pi/4, np.pi/2, np.pi/4, np.pi/2]
T = np.eye(4)

for i in range(1, model.njnt-1):
    b = model.body(f"link{i}")
    axis = model.joint(f"joint{i}").axis 
    T = T @ transform(b.pos, b.quat) @ joint_rotation(axis, q[i-1])

# hand 
hand = model.body("hand")
T = T @ transform(hand.pos, hand.quat)
print(T)

# comparing the off-the-shelf solution
data.qpos[:7] = q
mujoco.mj_forward(model, data)
h = data.body("hand")
print("pos error", np.abs(T[:3, 3] - h.xpos).max())
print("rot error", np.abs(T[:3, :3] - h.xmat.reshape(3, 3)).max())

# pos error 1.1102230246251565e-16
# rot error 5.273559366969494e-16


def fk(model, q):
    T = np.eye(4)
    for i in range(1, model.njnt-1):
        b = model.body(f"link{i}")
        axis = model.joint(f"joint{i}").axis 
        T = T @ transform(b.pos, b.quat) @ joint_rotation(axis, q[i-1])

    hand = model.body("hand")
    T = T @ transform(hand.pos, hand.quat)

    return (T[:3, 3], T[:3, :3])

rng = np.random.default_rng(0)             # 0 = seed: same "random" values every run
low, high = model.jnt_range[:7].T

worst_pos, worst_rot = 0.0, 0.0
for trial in range(100):
    
    q = rng.uniform(low, high) # one pose
    # print(q.round(2))
    data.qpos[:7] = q
    pos, rot = fk(model, q)
    
    # 1. use q, MuJoCo and update the poses
    mujoco.mj_forward(model, data)
    # 2. compute both errors, data.body("hand")
    hand_new = data.body("hand")
    pos_error = np.abs(pos - hand_new.xpos).max()
    rot_error = np.abs(rot - hand_new.xmat.reshape(3,3)).max()
    
    # 3. keep the largest so far
    if pos_error >= worst_pos:
        worst_pos = pos_error
    if rot_error >= worst_rot:
            worst_rot = rot_error
                
print(worst_pos, worst_rot)
assert worst_pos < 1e-6 and worst_rot < 1e-6   # fails loudly if FK breaks later


# Jacobian 

"""# Cross product review 
a = [0,0,1]
r = [0.5,0,0]
print(np.cross(a,r))
"""
"""def print_tree(model, body=0, depth=0):
    joints = [model.joint(j).name for j in range(model.njnt)
              if model.jnt_bodyid[j] == body]
    print("    " * depth + model.body(body).name, joints)

    for child in range(1, model.nbody):
        if model.body_parentid[child] == body:
            print_tree(model, child, depth + 1)

print_tree(model)
"""
def jacobian(model, q): 
    T = np.eye(4)
    positions, axes = [], []

    # loop 1: walk the chain, record each joint's world position and axis
    for i in range(1, 8): 
        b = model.body(f"link{i}")
        axis = model.joint(f"joint{i}").axis 
        T = T @ transform(b.pos, b.quat) @ joint_rotation(axis, q[i-1])
        positions.append(T[:3,3]) 
        axes.append(T[:3,:3] @ axis)

    # hand 
    hand = model.body("hand")
    T = T @ transform(hand.pos, hand.quat)
    position_hand = T[:3,3]

    # loop 2: one column per joint
    J = np.zeros((6, 7))
    for i in range(7):
        r = position_hand - positions[i]       # joint -> hand
        J[:3, i] = np.cross(axes[i], r)        # how the position moves
        J[3:, i] = axes[i]                     # how the orientation turns
    return J


# Test 
# test against MuJoCo on 100 random poses
rng = np.random.default_rng(0)
low, high = model.jnt_range[:7].T
hand_id = model.body("hand").id
jacp = np.zeros((3, model.nv))
jacr = np.zeros((3, model.nv))
worst = 0.0

for trial in range(100):
    q = rng.uniform(low, high)
    data.qpos[:7] = q
    mujoco.mj_forward(model, data)
    mujoco.mj_jacBody(model, data, jacp, jacr, hand_id)

    J = jacobian(model, q)
    J_mj = np.vstack([jacp[:, :7], jacr[:, :7]])
    worst = max(worst, np.abs(J - J_mj).max())

print("JACOBIAN",worst)
assert worst < 1e-6

# IK inverse kinematics 
# dq = Jᵀ · (J·Jᵀ + λ²·I)⁻¹ · dx
def dls_step(J, dx, lam=0.1):
    A = J @ J.T + lam*lam * np.eye(J.shape[0]) # size of I = number of rows in J
    y = np.linalg.solve(A, dx)     # y = A⁻¹·dx
    return J.T @ y                    # what's left of the formula?


q = model.key_qpos[0][:7].copy()
p0, _ = fk(model, q)
J = jacobian(model, q)
dq = dls_step(J[:3], np.array([0, 0, 0.01]))
p1, _ = fk(model, q + dq)
print("p1-p2",p1 - p0)

# position only IK
"""
Look: where is my hand now?
Compare: how far is the target?
Step: move the joints a bit that way.
Repeat until close enough.
"""
def ik_position(model, target, q0, iters=100, tol=1e-4):
    low, high = model.jnt_range[:7].T
    q = q0.copy()
    for k in range(iters):
        p, _ = fk(model, q)                  # 1. look
        error = target - p                   # 2. compare
        print(k, np.linalg.norm(error))
        if np.linalg.norm(error) < tol:      #    close enough?
            break
        J = jacobian(model, q)
        q = q + dls_step(J[:3], error)       # 3. step
        q = np.clip(q, low, high)            #    stay within joint limits
    return q, np.linalg.norm(error), k       # 4. the loop repeats


q_home = model.key_qpos[0][:7].copy()
p_home, _ = fk(model, q_home)
q, err, k = ik_position(model, p_home + [0.1, 0.1, -0.1], q_home)
print(err, k)


def rotation_error(R_target, R):
    R_err = R_target @ R.T
    quat, vec = np.zeros(4), np.zeros(3)
    mujoco.mju_mat2Quat(quat, R_err.flatten())
    mujoco.mju_quat2Vel(vec, quat, 1.0)
    return vec 


def ik(model, p_target, R_target, q0, iters=100):
    low, high = model.jnt_range[:7].T
    q = q0.copy()
    for k in range(iters):
        p, R = fk(model, q)
        e_pos = p_target - p
        e_rot = rotation_error(R_target, R)
        if np.linalg.norm(e_pos) < 1e-4 and np.linalg.norm(e_rot) < 1e-3:
            break
        error = np.concatenate([e_pos, e_rot])
        q = np.clip(q + dls_step(jacobian(model, q), error), low, high)
    return q, np.linalg.norm(e_pos), np.degrees(np.linalg.norm(e_rot)), k

# test 
q_home = model.key_qpos[0][:7].copy()
p_home, R_home = fk(model, q_home)

a = np.radians(30)
Rz = np.array([[np.cos(a), -np.sin(a), 0],
               [np.sin(a),  np.cos(a), 0],
               [0,          0,         1]])

q, e_p, e_deg, k = ik(model, p_home, Rz @ R_home, q_home)
print(e_p, e_deg, k)
print((q - q_home).round(3))


# Test
def Rz(a):
    return np.array([[np.cos(a), -np.sin(a), 0],
                     [np.sin(a),  np.cos(a), 0],
                     [0,          0,         1]])

rng = np.random.default_rng(0)
q_home = model.key_qpos[0][:7].copy()
p_home, R_home = fk(model, q_home)

for n in range(5):
    # p_t = p_home + rng.uniform(-0.15, 0.15, size=3)
    p_t = rng.uniform([0.3, -0.25, 0.1], [0.6, 0.25, 0.4])
    R_t = Rz(rng.uniform(-np.pi/4, np.pi/4)) @ R_home
    q, e_p, e_deg, k = ik(model, p_t, R_t, q_home)

    # check against mujoco
    data.qpos[:7] = q
    mujoco.mj_forward(model, data)
    real_p = data.body("hand").xpos
    real_err = np.linalg.norm(p_t - real_p)

    ok = real_err < 0.01 and e_deg < 10
    print(n, f"{real_err*1000:.3f} mm  {e_deg:.3f} deg  {k} steps", "PASS" if ok else "FAIL")
    
    if not ok:
        low, high = model.jnt_range[:7].T
        print("q          ", q.round(2))
        print("gap to low ", (q - low).round(2))
        print("gap to high", (high - q).round(2))
