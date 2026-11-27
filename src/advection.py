"""Potential-temperature advection and Newtonian relaxation"""


class AdvectionDiffusion:
    def __init__(self, sphere, relaxation_rate, background_flow_advects_theta):
        self.sphere = sphere
        self.relaxation_rate = relaxation_rate
        self.background_flow_advects_theta = background_flow_advects_theta

    def tendency(self, theta_anomaly, u, v):
        sp = self.sphere
        dx, dy = sp.gradient(theta_anomaly, realm="spec", grid="quad")
        if self.background_flow_advects_theta:
            u = u + sp.U
            v = v + sp.V
        transport = -u * (sp.dxthetam + dx) - v * (sp.dythetam + dy)
        relaxation = -self.relaxation_rate * sp.to_quad_grid(theta_anomaly)
        return sp.to_spectral(transport + relaxation)
