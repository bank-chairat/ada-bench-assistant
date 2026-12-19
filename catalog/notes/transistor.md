# Transistor
## What it does
A transistor is an electronic switch or amplifier. A small current into the base of a bipolar (BJT) transistor controls a larger current between collector and emitter. Always use a base resistor (for example 1 kohm) between a microcontroller pin and the base.
## Packages
Small black half-round packages (TO-92), such as 2N2222 or 2N3904, switch small loads. Larger packages with a metal tab (TO-220), such as TIP31 or TIP120, switch motors and other heavy loads. The pin order differs between parts, so check the datasheet.
## Motors and coils
When a transistor switches a motor or relay coil, put a diode across the coil (flyback diode) to protect the transistor from the voltage spike when it turns off.
