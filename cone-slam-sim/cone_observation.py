from dataclasses import dataclass


@dataclass
class ConeObservation:
    x: float
    y: float
    cone_id: int = -1      # which cone this is (true ID from the sim, for now)
    range: float = 0.0     # distance from car to cone (m), with noise
    bearing: float = 0.0   # angle from car's nose to cone (rad), with noise