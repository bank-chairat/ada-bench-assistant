# Motor
## DC motors
Never power a DC motor straight from a microcontroller pin; use a transistor or motor driver, a separate supply if needed, and a flyback diode.
## Servo motors
A hobby servo has three wires: power, ground and signal. The signal is a pulse every 20 ms whose width (about 1 to 2 ms) sets the angle. On an Arduino, the Servo library makes these pulses.
