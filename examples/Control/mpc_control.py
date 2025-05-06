# mp_control.py

import casadi as ca
from do_mpc.model import Model

class MPControl:
    def __init__(self):
        self.model = self._drone_point_mass_model()

    def _drone_point_mass_model(self):
        model_type = 'continuous'
        model = Model(model_type)

        # State variables: position and velocity
        x = model.set_variable(var_type='_x', var_name='x')
        y = model.set_variable(var_type='_x', var_name='y')
        #z = model.set_variable(var_type='_x', var_name='z')
        vx = model.set_variable(var_type='_x', var_name='vx')
        vy = model.set_variable(var_type='_x', var_name='vy')
        # vz = model.set_variable(var_type='_x', var_name='vz')

        # Control inputs: acceleration (world frame)
        ax = model.set_variable(var_type='_u', var_name='ax')
        ay = model.set_variable(var_type='_u', var_name='ay')
        #az = model.set_variable(var_type='_u', var_name='az')  # Assumes gravity compensation

        # ✅ Define time-varying parameters
        x_ref = model.set_variable('_tvp', 'x_ref')
        y_ref = model.set_variable('_tvp', 'y_ref')


        # Dynamics
        model.set_rhs('x', vx)
        model.set_rhs('y', vy)
        #model.set_rhs('z', vz)
        model.set_rhs('vx', ax)
        model.set_rhs('vy', ay)
       #model.set_rhs('vz', az - 9.81)  # gravity

        model.setup()
        return model

    def get_model(self):
        return self.model
