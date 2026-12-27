# Other parts
## Voltage regulator (7805)
The 7805 gives a steady 5 V from a higher DC input. In the TO-220 package, seen from the front with the pins down: pin 1 input, pin 2 ground, pin 3 output. The input must be at least about 2 V above the output, so 7 V or more (up to 35 V). The datasheet test circuit uses 0.33 uF from input to ground and 0.1 uF from output to ground. It gives up to about 1 A; the extra voltage turns into heat, so it gets hot and may need a heatsink.
