FK and Jacobian match MuJoCo to about 1e-15 on 100 random poses.
IK is damped least-squares with λ = 0.1.
5/5 targets in the block workspace passed.
In an earlier, larger box, one target was out of reach (31 mm short).
        # p_t = p_home + rng.uniform(-0.15, 0.15, size=3)
