from do_mpc import controller

def setup_mpc(model, ref_traj_window):
    mpc = controller.MPC(model)
    mpc.set_param(n_horizon=40, t_step=1/48)  # match CTRL_FREQ

    mterm = 10 * ((model.x['x'] - model.tvp['x_ref'])**2 + 
                (model.x['y'] - model.tvp['y_ref'])**2)

    lterm = mterm + 1e-2*(model.u['ax']**2 + model.u['ay']**2 + model.u['az']**2)


    mpc.set_objective(mterm=mterm, lterm=lterm)
    mpc.set_rterm(ax=0.0, ay=0.0, az=0.0)

    mpc.bounds['lower', '_u', 'ax'] = -50
    mpc.bounds['upper', '_u', 'ax'] = 50
    mpc.bounds['lower', '_u', 'ay'] = -50
    mpc.bounds['upper', '_u', 'ay'] = 50
    mpc.bounds['lower', '_u', 'az'] = -50
    mpc.bounds['upper', '_u', 'az'] = 50

    tvp_template = mpc.get_tvp_template()

    def tvp_fun(t_now):
        for k in range(len(tvp_template['_tvp'])):
            idx = min(k, len(ref_traj_window) - 1)
            tvp_template['_tvp', k, 'x_ref'] = ref_traj_window[idx][0]
            tvp_template['_tvp', k, 'y_ref'] = ref_traj_window[idx][1]
        return tvp_template

    mpc.set_tvp_fun(tvp_fun)
    mpc.setup()
    return mpc
