from pathlib import Path
import TraceX

def do_stuff(file):
    with open(file, 'rb') as input_file:
        file_data = input_file.read()

    trace = TraceX.TraceX(file_data)
    trace.plot_thread_execution(False)
    trace.plot_thread_execution(False, 216000000)
    trace.plot_thread_execution(True)
    pass


if __name__ == '__main__':
    file = Path("./traceBuffer.trx")
    do_stuff(file)

