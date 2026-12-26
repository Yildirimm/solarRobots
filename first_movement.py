import mujoco 
import mujoco.viewer
import time 
import numpy as np 

model = mujoco.MjModel.from_xml_path("mujoco_menagerie/franka_emika_panda/scene.xml")
data = mujoco.MjData(model)

# 1: print model.nq, model.nv, model.nu, model.nsensor
"""
mjtSize nq;                     // number of generalized coordinates = dim(qpos)
mjtSize nv;                     // number of degrees of freedom = dim(qvel)
mjtSize nu;                     // number of scalar controls = dim(ctrl)
mjtSize nsensor;                // number of sensors
"""

print(f"model.nq:{model.nq},\nmodel.nv:{model.nv},\nmodel.nu:{model.nu},\nmodel.nsensor:{model.nsensor}")


# 2: loop over the joints, printing each name and range

for joint in range(model.njnt):
    print(model.joint(joint).name, model.joint(joint).range)

# 3: print actuators and ranges as well as the controller parts kp,kv
for i in range(model.nu):
    a = model.actuator(i)
    print(a.name, a.ctrlrange, a.gainprm[:3], a.biasprm[:3])
    if -a.gainprm[0] == a.biasprm[1]:
        print(f"position servos,{-a.gainprm[0] == a.biasprm[1]}\n")
         

print(f"printing control and shape:{data.ctrl}, {data.ctrl.shape}")

# 4: forward kinematics 
my_initial_pos = data.qpos.copy()
print("data.qpos", data.qpos)
print("hand pos", data.body("hand").xpos)

data.qpos[3] = -2.0
mujoco.mj_forward(model, data)
print("data.qpos", data.qpos)
print("hand pos", data.body("hand").xpos)
print("hand pos", data.body("hand").xmat.reshape(3,3))

# investigate "hand"
print(dir(data.body("hand")))
print(data.body("hand").xpos)

# keyframe 
print("model.nkey", model.nkey)
if  model.nkey > 0 :
    mujoco.mj_resetDataKeyframe(model, data, 0)
    new_pos = data.qpos 
print(my_initial_pos, new_pos)

print("\n\nso far successful")

# moving the arm 
"""
1- reset to the keyframe
2- set the home values 
3- viewer passive mode
4- run mj_Step in a loop"""

mujoco.mj_resetDataKeyframe(model, data, 0)

with mujoco.viewer.launch_passive(model, data) as viewer: 
    
    target = data.qpos[:7].copy()   # home pose, saved once

    start = time.time()
    while viewer.is_running() and time.time() - start < 10:

        step_start = time.time()
        mujoco.mj_step(model, data)
        
        # Pick up changes to the physics state, apply perturbations, update options from GUI.
        viewer.sync()

        time_until_next_step = model.opt.timestep - (time.time() - step_start)
        if time_until_next_step > 0:
            time.sleep(time_until_next_step)

        # Goal to reach 
        A = 0.5 # radians 
        w = 2 
        data.ctrl[0] = target[0] + A * np.sin(w * data.time)
        data.ctrl[7] = 255
        
        # print if it is working 
        if int(data.time * 100) % 100 == 0:
            print("WORKING", data.time, data.ctrl[0], data.qpos[0])


        