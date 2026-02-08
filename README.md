# TraceXParser
A python file to decode and make thread plots for TraceX data.

It accepts binary data extracted from the target.

## Basic usage:

```    
with open(file, 'rb') as input_file:
    file_data = input_file.read()

trace = TraceX.TraceX(file_data)

trace.plot_thread_execution(False)
```

## Different plot x axis 
There are three different x axises to chose from
### Using trace time stamps
Outputs the chart using the timestamp of the tracebuffer without and extra processing 

```trace.plot_thread_execution(False)```

Example:

![timestamp](img/timestamp.png)

### Using real time
Outputs the chart using the timestamp of the tracebuffer with real time elapsed as the x axis

```
timestamp_freq = 216000000
trace.plot_thread_execution(False, timestamp_freq)
```

Example:

![timestamp](img/realtime.png)

### Using even space for all event
Outputs the chart using the timestamp of the tracebuffer where each event has the same length

```trace.plot_thread_execution(True)```

Example:

![timestamp](img/sequential.png)

