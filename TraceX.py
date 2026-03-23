import struct
from dataclasses import dataclass
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

BIG_ENDIAN          = 1
LITTLE_ENDIAN       = 2

endianess  = {
    BIG_ENDIAN      : ">",
    LITTLE_ENDIAN   : "<"
}

TYPE_NOT_VALID          = 0
TYPE_THREAD             = 1
TYPE_TIMER              = 2
TYPE_QUEUE              = 3
TYPE_SEMAPHORE          = 4
TYPE_MUTEX              = 5
TYPE_EVENT_FLAG_GROUPS  = 6
TYPE_BLOCK_POOL         = 7
TYPE_BYTE_POOL          = 8

get_type = [
    "NOT_VALID",
    "THREAD",
    "TIMER",
    "QUEUE",
    "SEMAPHORE",
    "MUTEX",
    "EVENT_FLAG_GROUPS",
    "BLOCK_POOL",
    "BYTE_POOL"]

class TraceEvents:
    TX_TRACE_NO_EVENT                                       = 0
    TX_TRACE_THREAD_RESUME                                  = 1
    TX_TRACE_THREAD_SUSPEND                                 = 2
    TX_TRACE_ISR_ENTER                                      = 3
    TX_TRACE_ISR_EXIT                                       = 4
    TX_TRACE_TIME_SLICE                                     = 5
    TX_TRACE_RUNNING                                        = 6
    TX_TRACE_BLOCK_ALLOCATE                                 = 10
    TX_TRACE_BLOCK_POOL_CREATE                              = 11
    TX_TRACE_BLOCK_POOL_DELETE                              = 12
    TX_TRACE_BLOCK_POOL_INFO_GET                            = 13
    TX_TRACE_BLOCK_POOL_PERFORMANCE_INFO_GET                = 14
    TX_TRACE_BLOCK_POOL__PERFORMANCE_SYSTEM_INFO_GET        = 15
    TX_TRACE_BLOCK_POOL_PRIORITIZE                          = 16
    TX_TRACE_BLOCK_RELEASE                                  = 17
    TX_TRACE_BYTE_ALLOCATE                                  = 20
    TX_TRACE_BYTE_POOL_CREATE                               = 21
    TX_TRACE_BYTE_POOL_DELETE                               = 22
    TX_TRACE_BYTE_POOL_INFO_GET                             = 23
    TX_TRACE_BYTE_POOL_PERFORMANCE_INFO_GET                 = 24
    TX_TRACE_BYTE_POOL__PERFORMANCE_SYSTEM_INFO_GET         = 25
    TX_TRACE_BYTE_POOL_PRIORITIZE                           = 26
    TX_TRACE_BYTE_RELEASE                                   = 27
    TX_TRACE_EVENT_FLAGS_CREATE                             = 30
    TX_TRACE_EVENT_FLAGS_DELETE                             = 31
    TX_TRACE_EVENT_FLAGS_GET                                = 32
    TX_TRACE_EVENT_FLAGS_INFO_GET                           = 33
    TX_TRACE_EVENT_FLAGS_PERFORMANCE_INFO_GET               = 34
    TX_TRACE_EVENT_FLAGS__PERFORMANCE_SYSTEM_INFO_GET       = 35
    TX_TRACE_EVENT_FLAGS_SET                                = 36
    TX_TRACE_EVENT_FLAGS_SET_NOTIFY                         = 37
    TX_TRACE_INTERRUPT_CONTROL                              = 40
    TX_TRACE_MUTEX_CREATE                                   = 50
    TX_TRACE_MUTEX_DELETE                                   = 51
    TX_TRACE_MUTEX_GET                                      = 52
    TX_TRACE_MUTEX_INFO_GET                                 = 53
    TX_TRACE_MUTEX_PERFORMANCE_INFO_GET                     = 54
    TX_TRACE_MUTEX_PERFORMANCE_SYSTEM_INFO_GET              = 55
    TX_TRACE_MUTEX_PRIORITIZE                               = 56
    TX_TRACE_MUTEX_PUT                                      = 57
    TX_TRACE_QUEUE_CREATE                                   = 60
    TX_TRACE_QUEUE_DELETE                                   = 61
    TX_TRACE_QUEUE_FLUSH                                    = 62
    TX_TRACE_QUEUE_FRONT_SEND                               = 63
    TX_TRACE_QUEUE_INFO_GET                                 = 64
    TX_TRACE_QUEUE_PERFORMANCE_INFO_GET                     = 65
    TX_TRACE_QUEUE_PERFORMANCE_SYSTEM_INFO_GET              = 66
    TX_TRACE_QUEUE_PRIORITIZE                               = 67
    TX_TRACE_QUEUE_RECEIVE                                  = 68
    TX_TRACE_QUEUE_SEND                                     = 69
    TX_TRACE_QUEUE_SEND_NOTIFY                              = 70
    TX_TRACE_SEMAPHORE_CEILING_PUT                          = 80
    TX_TRACE_SEMAPHORE_CREATE                               = 81
    TX_TRACE_SEMAPHORE_DELETE                               = 82
    TX_TRACE_SEMAPHORE_GET                                  = 83
    TX_TRACE_SEMAPHORE_INFO_GET                             = 84
    TX_TRACE_SEMAPHORE_PERFORMANCE_INFO_GET                 = 85
    TX_TRACE_SEMAPHORE__PERFORMANCE_SYSTEM_INFO_GET         = 86
    TX_TRACE_SEMAPHORE_PRIORITIZE                           = 87
    TX_TRACE_SEMAPHORE_PUT                                  = 88
    TX_TRACE_SEMAPHORE_PUT_NOTIFY                           = 89
    TX_TRACE_THREAD_CREATE                                  = 100
    TX_TRACE_THREAD_DELETE                                  = 101
    TX_TRACE_THREAD_ENTRY_EXIT_NOTIFY                       = 102
    TX_TRACE_THREAD_IDENTIFY                                = 103
    TX_TRACE_THREAD_INFO_GET                                = 104
    TX_TRACE_THREAD_PERFORMANCE_INFO_GET                    = 105
    TX_TRACE_THREAD_PERFORMANCE_SYSTEM_INFO_GET             = 106
    TX_TRACE_THREAD_PREEMPTION_CHANGE                       = 107
    TX_TRACE_THREAD_PRIORITY_CHANGE                         = 108
    TX_TRACE_THREAD_RELINQUISH                              = 109
    TX_TRACE_THREAD_RESET                                   = 110
    TX_TRACE_THREAD_RESUME_API                              = 111
    TX_TRACE_THREAD_SLEEP                                   = 112
    TX_TRACE_THREAD_STACK_ERROR_NOTIFY                      = 113
    TX_TRACE_THREAD_SUSPEND_API                             = 114
    TX_TRACE_THREAD_TERMINATE                               = 115
    TX_TRACE_THREAD_TIME_SLICE_CHANGE                       = 116
    TX_TRACE_THREAD_WAIT_ABORT                              = 117
    TX_TRACE_TIME_GET                                       = 120
    TX_TRACE_TIME_SET                                       = 121
    TX_TRACE_TIMER_ACTIVATE                                 = 122
    TX_TRACE_TIMER_CHANGE                                   = 123
    TX_TRACE_TIMER_CREATE                                   = 124
    TX_TRACE_TIMER_DEACTIVATE                               = 125
    TX_TRACE_TIMER_DELETE                                   = 126
    TX_TRACE_TIMER_INFO_GET                                 = 127
    TX_TRACE_TIMER_PERFORMANCE_INFO_GET                     = 128
    TX_TRACE_TIMER_PERFORMANCE_SYSTEM_INFO_GET              = 129

get_event_name = dict({
TraceEvents.TX_TRACE_THREAD_RESUME:     "THREAD_RESUME"                                  ,
TraceEvents.TX_TRACE_THREAD_SUSPEND:     "THREAD_SUSPEND"                                 ,
TraceEvents.TX_TRACE_ISR_ENTER:     "ISR_ENTER"                                      ,
TraceEvents.TX_TRACE_ISR_EXIT:     "ISR_EXIT"                                       ,
TraceEvents.TX_TRACE_TIME_SLICE:     "TIME_SLICE"                                     ,
TraceEvents.TX_TRACE_RUNNING:     "RUNNING"                                        ,
TraceEvents.TX_TRACE_BLOCK_ALLOCATE:     "BLOCK_ALLOCATE"                                 ,
TraceEvents.TX_TRACE_BLOCK_POOL_CREATE:     "BLOCK_POOL_CREATE"                              ,
TraceEvents.TX_TRACE_BLOCK_POOL_DELETE:     "BLOCK_POOL_DELETE"                              ,
TraceEvents.TX_TRACE_BLOCK_POOL_INFO_GET:     "BLOCK_POOL_INFO_GET"                            ,
TraceEvents.TX_TRACE_BLOCK_POOL_PERFORMANCE_INFO_GET:     "BLOCK_POOL_PERFORMANCE_INFO_GET"                ,
TraceEvents.TX_TRACE_BLOCK_POOL__PERFORMANCE_SYSTEM_INFO_GET:     "BLOCK_POOL__PERFORMANCE_SYSTEM_INFO_GET"        ,
TraceEvents.TX_TRACE_BLOCK_POOL_PRIORITIZE:     "BLOCK_POOL_PRIORITIZE"                          ,
TraceEvents.TX_TRACE_BLOCK_RELEASE:     "BLOCK_RELEASE"                                  ,
TraceEvents.TX_TRACE_BYTE_ALLOCATE:     "BYTE_ALLOCATE"                                  ,
TraceEvents.TX_TRACE_BYTE_POOL_CREATE:     "BYTE_POOL_CREATE"                               ,
TraceEvents.TX_TRACE_BYTE_POOL_DELETE:     "BYTE_POOL_DELETE"                               ,
TraceEvents.TX_TRACE_BYTE_POOL_INFO_GET:     "BYTE_POOL_INFO_GET"                             ,
TraceEvents.TX_TRACE_BYTE_POOL_PERFORMANCE_INFO_GET:     "BYTE_POOL_PERFORMANCE_INFO_GET"                 ,
TraceEvents.TX_TRACE_BYTE_POOL__PERFORMANCE_SYSTEM_INFO_GET:     "BYTE_POOL__PERFORMANCE_SYSTEM_INFO_GET"         ,
TraceEvents.TX_TRACE_BYTE_POOL_PRIORITIZE:     "BYTE_POOL_PRIORITIZE"                           ,
TraceEvents.TX_TRACE_BYTE_RELEASE:     "BYTE_RELEASE"                                   ,
TraceEvents.TX_TRACE_EVENT_FLAGS_CREATE:     "EVENT_FLAGS_CREATE"                             ,
TraceEvents.TX_TRACE_EVENT_FLAGS_DELETE:     "EVENT_FLAGS_DELETE"                             ,
TraceEvents.TX_TRACE_EVENT_FLAGS_GET:     "EVENT_FLAGS_GET"                                ,
TraceEvents.TX_TRACE_EVENT_FLAGS_INFO_GET:     "EVENT_FLAGS_INFO_GET"                           ,
TraceEvents.TX_TRACE_EVENT_FLAGS_PERFORMANCE_INFO_GET:     "EVENT_FLAGS_PERFORMANCE_INFO_GET"               ,
TraceEvents.TX_TRACE_EVENT_FLAGS__PERFORMANCE_SYSTEM_INFO_GET:     "EVENT_FLAGS__PERFORMANCE_SYSTEM_INFO_GET"       ,
TraceEvents.TX_TRACE_EVENT_FLAGS_SET:     "EVENT_FLAGS_SET"                                ,
TraceEvents.TX_TRACE_EVENT_FLAGS_SET_NOTIFY:     "EVENT_FLAGS_SET_NOTIFY"                         ,
TraceEvents.TX_TRACE_INTERRUPT_CONTROL:     "INTERRUPT_CONTROL"                              ,
TraceEvents.TX_TRACE_MUTEX_CREATE:     "MUTEX_CREATE"                                   ,
TraceEvents.TX_TRACE_MUTEX_DELETE:     "MUTEX_DELETE"                                   ,
TraceEvents.TX_TRACE_MUTEX_GET:     "MUTEX_GET"                                      ,
TraceEvents.TX_TRACE_MUTEX_INFO_GET:     "MUTEX_INFO_GET"                                 ,
TraceEvents.TX_TRACE_MUTEX_PERFORMANCE_INFO_GET:     "MUTEX_PERFORMANCE_INFO_GET"                     ,
TraceEvents.TX_TRACE_MUTEX_PERFORMANCE_SYSTEM_INFO_GET:     "MUTEX_PERFORMANCE_SYSTEM_INFO_GET"              ,
TraceEvents.TX_TRACE_MUTEX_PRIORITIZE:     "MUTEX_PRIORITIZE"                               ,
TraceEvents.TX_TRACE_MUTEX_PUT:     "MUTEX_PUT"                                      ,
TraceEvents.TX_TRACE_QUEUE_CREATE:     "QUEUE_CREATE"                                   ,
TraceEvents.TX_TRACE_QUEUE_DELETE:     "QUEUE_DELETE"                                   ,
TraceEvents.TX_TRACE_QUEUE_FLUSH:     "QUEUE_FLUSH"                                    ,
TraceEvents.TX_TRACE_QUEUE_FRONT_SEND:     "QUEUE_FRONT_SEND"                               ,
TraceEvents.TX_TRACE_QUEUE_INFO_GET:     "QUEUE_INFO_GET"                                 ,
TraceEvents.TX_TRACE_QUEUE_PERFORMANCE_INFO_GET:     "QUEUE_PERFORMANCE_INFO_GET"                     ,
TraceEvents.TX_TRACE_QUEUE_PERFORMANCE_SYSTEM_INFO_GET:     "QUEUE_PERFORMANCE_SYSTEM_INFO_GET"              ,
TraceEvents.TX_TRACE_QUEUE_PRIORITIZE:     "QUEUE_PRIORITIZE"                               ,
TraceEvents.TX_TRACE_QUEUE_RECEIVE:     "QUEUE_RECEIVE"                                  ,
TraceEvents.TX_TRACE_QUEUE_SEND:     "QUEUE_SEND"                                     ,
TraceEvents.TX_TRACE_QUEUE_SEND_NOTIFY:     "QUEUE_SEND_NOTIFY"                              ,
TraceEvents.TX_TRACE_SEMAPHORE_CEILING_PUT:     "SEMAPHORE_CEILING_PUT"                          ,
TraceEvents.TX_TRACE_SEMAPHORE_CREATE:     "SEMAPHORE_CREATE"                               ,
TraceEvents.TX_TRACE_SEMAPHORE_DELETE:     "SEMAPHORE_DELETE"                               ,
TraceEvents.TX_TRACE_SEMAPHORE_GET:     "SEMAPHORE_GET"                                  ,
TraceEvents.TX_TRACE_SEMAPHORE_INFO_GET:     "SEMAPHORE_INFO_GET"                             ,
TraceEvents.TX_TRACE_SEMAPHORE_PERFORMANCE_INFO_GET:     "SEMAPHORE_PERFORMANCE_INFO_GET"                 ,
TraceEvents.TX_TRACE_SEMAPHORE__PERFORMANCE_SYSTEM_INFO_GET:     "SEMAPHORE__PERFORMANCE_SYSTEM_INFO_GET"         ,
TraceEvents.TX_TRACE_SEMAPHORE_PRIORITIZE:     "SEMAPHORE_PRIORITIZE"                           ,
TraceEvents.TX_TRACE_SEMAPHORE_PUT:     "SEMAPHORE_PUT"                                  ,
TraceEvents.TX_TRACE_SEMAPHORE_PUT_NOTIFY:     "SEMAPHORE_PUT_NOTIFY"                           ,
TraceEvents.TX_TRACE_THREAD_CREATE:     "THREAD_CREATE"                                  ,
TraceEvents.TX_TRACE_THREAD_DELETE:     "THREAD_DELETE"                                  ,
TraceEvents.TX_TRACE_THREAD_ENTRY_EXIT_NOTIFY:     "THREAD_ENTRY_EXIT_NOTIFY"                       ,
TraceEvents.TX_TRACE_THREAD_IDENTIFY:     "THREAD_IDENTIFY"                                ,
TraceEvents.TX_TRACE_THREAD_INFO_GET:     "THREAD_INFO_GET"                                ,
TraceEvents.TX_TRACE_THREAD_PERFORMANCE_INFO_GET:     "THREAD_PERFORMANCE_INFO_GET"                    ,
TraceEvents.TX_TRACE_THREAD_PERFORMANCE_SYSTEM_INFO_GET:     "THREAD_PERFORMANCE_SYSTEM_INFO_GET"             ,
TraceEvents.TX_TRACE_THREAD_PREEMPTION_CHANGE:     "THREAD_PREEMPTION_CHANGE"                       ,
TraceEvents.TX_TRACE_THREAD_PRIORITY_CHANGE:     "THREAD_PRIORITY_CHANGE"                         ,
TraceEvents.TX_TRACE_THREAD_RELINQUISH:     "THREAD_RELINQUISH"                              ,
TraceEvents.TX_TRACE_THREAD_RESET:     "THREAD_RESET"                                   ,
TraceEvents.TX_TRACE_THREAD_RESUME_API:     "THREAD_RESUME_API"                              ,
TraceEvents.TX_TRACE_THREAD_SLEEP:     "THREAD_SLEEP"                                   ,
TraceEvents.TX_TRACE_THREAD_STACK_ERROR_NOTIFY:     "THREAD_STACK_ERROR_NOTIFY"                      ,
TraceEvents.TX_TRACE_THREAD_SUSPEND_API:     "THREAD_SUSPEND_API"                             ,
TraceEvents.TX_TRACE_THREAD_TERMINATE:     "THREAD_TERMINATE"                               ,
TraceEvents.TX_TRACE_THREAD_TIME_SLICE_CHANGE:     "THREAD_TIME_SLICE_CHANGE"                       ,
TraceEvents.TX_TRACE_THREAD_WAIT_ABORT:     "THREAD_WAIT_ABORT"                              ,
TraceEvents.TX_TRACE_TIME_GET:     "TIME_GET"                                       ,
TraceEvents.TX_TRACE_TIME_SET:     "TIME_SET"                                       ,
TraceEvents.TX_TRACE_TIMER_ACTIVATE:     "TIMER_ACTIVATE"                                 ,
TraceEvents.TX_TRACE_TIMER_CHANGE:     "TIMER_CHANGE"                                   ,
TraceEvents.TX_TRACE_TIMER_CREATE:     "TIMER_CREATE"                                   ,
TraceEvents.TX_TRACE_TIMER_DEACTIVATE:     "TIMER_DEACTIVATE"                               ,
TraceEvents.TX_TRACE_TIMER_DELETE:     "TIMER_DELETE"                                   ,
TraceEvents.TX_TRACE_TIMER_INFO_GET:     "TIMER_INFO_GET"                                 ,
TraceEvents.TX_TRACE_TIMER_PERFORMANCE_INFO_GET:     "TIMER_PERFORMANCE_INFO_GET"                     ,
TraceEvents.TX_TRACE_TIMER_PERFORMANCE_SYSTEM_INFO_GET:     "TIMER_PERFORMANCE_SYSTEM_INFO_GET"              ,
})

THREAD_POINTER_IDLE = 0xF0F0F0F0
THREAD_POINTER_IRQ = 0xFFFFFFFF


@dataclass(order=True)
class registry_entry:
    type            : int
    available       : int
    reserved        : int
    pointer         : int
    parameter_1     : int
    parameter_2     : int
    name            : str

@dataclass(order=True)
class trace_entry:
    thread_pointer  : int
    thread_priority : int
    event_id        : int
    event_name      : str
    time_stamp: int
    information_1: int
    information_2: int
    information_3: int
    information_4: int


@dataclass(order=True)
class thread_status:
    name : str
    priority : int
    active : bool
    waiting : bool
    waiting_start : int
    start_timestamp : int
    last_timestamp : int
    runs : list[tuple]
    waits : list[tuple]

class WaitQueue:
    def __init__(self):
        self._queues: dict[int, list[int]] = {}

    def add(self, pointer: int, priority: int):
        q = self._queues.setdefault(priority, [])
        if pointer not in q:
            q.append(pointer)

    def add_front(self, pointer: int, priority: int):
        q = self._queues.setdefault(priority, [])
        if pointer not in q:
            q.insert(0, pointer)

    def remove(self, pointer: int, priority: int):
        q = self._queues.get(priority)
        if q and pointer in q:
            q.remove(pointer)

    def pop_best(self):
        best_prio = min((p for p, q in self._queues.items() if q), default=None)
        if best_prio is None:
            return None
        return self._queues[best_prio].pop(0)

    def best_or_idle(self) -> int:
        return self.pop_best() or THREAD_POINTER_IDLE

class TraceX:
    TRACE_HEADER_SIZE = 32
    TRACE_DATA_SIZE = 32
    TRACE_HEADER = 0x54585442
    # init assumes a bytearray with the tracebuffer only.
    def __init__(self, tracex_data):
        if len(tracex_data) < self.TRACE_HEADER_SIZE:
            print("Tracedata to short to contain header")
            raise ValueError

        # Read flag and determine endianness
        if struct.unpack('<I', tracex_data[0:4])[0] == self.TRACE_HEADER:
            self.data_endian = LITTLE_ENDIAN
        elif struct.unpack('>I', tracex_data[0:4])[0] == self.TRACE_HEADER:
            self.data_endian = BIG_ENDIAN
        else:
            print("Bad header")
            raise ValueError

        # decode header
        self.time_valid_mask = struct.unpack(endianess[self.data_endian] + 'I', tracex_data[4:8])[0]
        self.trace_base_addr = struct.unpack(endianess[self.data_endian] + 'I', tracex_data[8:12])[0]
        self.trace_registry_start = struct.unpack(endianess[self.data_endian] + 'I', tracex_data[12:16])[0] - self.trace_base_addr
        self.trace_registry_name_size = struct.unpack(endianess[self.data_endian] + 'H', tracex_data[18:20])[0]
        self.trace_registry_end = struct.unpack(endianess[self.data_endian] + 'I', tracex_data[20:24])[0] - self.trace_base_addr
        self.trace_buffer_start = struct.unpack(endianess[self.data_endian] + 'I', tracex_data[24:28])[0] - self.trace_base_addr
        self.trace_buffer_end = struct.unpack(endianess[self.data_endian] + 'I', tracex_data[28:32])[0] - self.trace_base_addr
        self.trace_buffer_current_pointer = int((struct.unpack(endianess[self.data_endian] + 'I', tracex_data[32:36])[0] - self.trace_buffer_start - self.trace_base_addr) / self.TRACE_DATA_SIZE)

        self.extract_registry(tracex_data)
        self.extract_payload(tracex_data)

        # Thread priorities
        self.thread_priorities = {THREAD_POINTER_IRQ: 0, THREAD_POINTER_IDLE: 0xFFFFFFFF}
        for reg in self.registries:
            if reg.type == TYPE_THREAD and reg.pointer not in self.thread_priorities:
                self.thread_priorities[reg.pointer] = (reg.reserved >> 8) & 0xFF

        self.timestamp = 0

        pass

    def extract_payload(self, tracex_data):
        # create list of trace entries
        self.trace_payload_block_size = self.trace_buffer_end - self.trace_buffer_start
        self.trace_block = tracex_data[self.trace_buffer_start:self.trace_buffer_end]
        if (self.trace_payload_block_size % self.TRACE_DATA_SIZE) != 0:
            print(
                f"Size of trace data {self.trace_payload_block_size} is not of a multiple of the trace data entry size {self.TRACE_DATA_SIZE}, this could lead to issues")

        self.n_trace_entries = self.trace_payload_block_size // self.TRACE_DATA_SIZE
        self.trace_events = self.n_trace_entries * [trace_entry(0, 0, 0, 0, "", 0, 0, 0, 0)]
        for i in range(self.n_trace_entries):
            pointer, priority, event_id, time_stamp, info1, info2, info3, info4 = struct.unpack(
                endianess[self.data_endian] + '8I',
                self.trace_block[i * self.TRACE_DATA_SIZE:(i + 1) * self.TRACE_DATA_SIZE])
            if event_id not in get_event_name:
                self.trace_events[i] = trace_entry(pointer, priority, event_id, "Unknown event", time_stamp,
                                                   info1, info2, info3, info4)
            else:
                self.trace_events[i] = trace_entry(pointer, priority, event_id, get_event_name[event_id], time_stamp,
                                                   info1, info2, info3, info4)

        # Re-sort the entries so that they are in order
        self.trace_events = self.trace_events[self.trace_buffer_current_pointer:] + self.trace_events[:self.trace_buffer_current_pointer]

        #check for wraparound of the timestamps
        first_time_stamp = self.trace_events[0].time_stamp
        for i in range(len(self.trace_events)):
            if self.trace_events[i].event_id != TraceEvents.TX_TRACE_NO_EVENT:
                if self.trace_events[i].time_stamp < first_time_stamp:
                    #solution is to just add 2^32 to the wrapped around timestamps
                    self.trace_events[i].time_stamp += 2**32


    def extract_registry(self, tracex_data):
        self.registry_block_size = self.trace_registry_end - self.trace_registry_start
        self.registry_block = tracex_data[self.trace_registry_start:self.trace_buffer_end]
        self.registry_entry_size = 16 + self.trace_registry_name_size
        # create list of registry entries
        if (self.registry_block_size % self.registry_entry_size) != 0:
            print(
                f"Size of registry {self.registry_block_size} is not of a multiple of the registry size {self.registry_entry_size}, this could lead to issues")

        self.n_registries = self.registry_block_size // self.registry_entry_size
        self.registries = []

        # Add init/default thread and IRQ
        self.registries.append(registry_entry(TYPE_THREAD, 0, -2, THREAD_POINTER_IRQ, 0, 0, "Interrupt"))
        self.registries.append(registry_entry(TYPE_THREAD, 0, -1, THREAD_POINTER_IDLE, 0, 0, "Initialize/Idle"))

        for i in range(self.n_registries):
            available, reg_type, reserved, pointer, parameter1, parameter2, name = struct.unpack(
                endianess[self.data_endian] + '2BH3I' + str(self.trace_registry_name_size) + 's',
                self.registry_block[i * self.registry_entry_size:(i + 1) * self.registry_entry_size])
            if available == 0:
                self.registries.append(registry_entry(reg_type, available, reserved, pointer, parameter1, parameter2, name.decode('utf-8', "ignore").rstrip('\x00')))


        self.registries = sorted(self.registries, key=lambda x: x.reserved)

    def get_timestamp(self, sequential, timestamp, tickfreq=None):
        if sequential:
            return self.timestamp
        elif tickfreq is not None:
            return timestamp / tickfreq
        else:
            return timestamp

    def increse_seq_timestamp(self):
        self.timestamp += 1

    def plot_thread_execution(self, sequential = False, tick_freq=None):

        registry_threads = []
        thr_status = {}

        i = self.get_first_valid_event()

        # get threads from registry
        for registry in self.registries:
            if registry.type == TYPE_THREAD:
                registry_threads.append(registry)
                prio = self.thread_priorities.get(registry.pointer, 0xFFFF)
                thr_status[registry.pointer] = thread_status(registry.name, prio, False, False, 0, 0, 0, [], [])

        n_threads = len(registry_threads)

        wait_q = WaitQueue()

        #special handling for the first event
        thread_executing = self.trace_events[i].thread_pointer
        thr_status[thread_executing].start_timestamp = self.get_timestamp(sequential, self.trace_events[i].time_stamp, tick_freq)
        thr_status[thread_executing].last_timestamp = self.get_timestamp(sequential, self.trace_events[i].time_stamp, tick_freq)
        thr_status[thread_executing].active = True

        final_timestamp = 0
        first_timstamp = self.get_timestamp(sequential, self.trace_events[i].time_stamp, tick_freq)
        i += 1

        # figure out each individual threads execution times
        for event in self.trace_events[i:]:

            if event.event_id == TraceEvents.TX_TRACE_NO_EVENT:
                continue

            final_timestamp = self.get_timestamp(sequential, event.time_stamp, tick_freq)

            new_thread_ptr = thread_executing
            match event.event_id:
                case TraceEvents.TX_TRACE_THREAD_RESUME:
                    if not thr_status[event.information_1].waiting:
                        thr_status[event.information_1].waiting = True
                        thr_status[event.information_1].waiting_start = self.get_timestamp(sequential, event.time_stamp, tick_freq)
                    wait_q.add(event.information_1, thr_status[event.information_1].priority)
                    # Preemption
                    if thr_status[event.information_1].priority < thr_status[thread_executing].priority:
                        if thread_executing != THREAD_POINTER_IDLE and thread_executing != THREAD_POINTER_IRQ:
                            if not thr_status[thread_executing].waiting:
                                thr_status[thread_executing].waiting = True
                                thr_status[thread_executing].waiting_start = self.get_timestamp(sequential, event.time_stamp, tick_freq)
                            wait_q.add(thread_executing, thr_status[thread_executing].priority)
                        wait_q.remove(event.information_1, thr_status[event.information_1].priority)
                        new_thread_ptr = event.information_1
                case TraceEvents.TX_TRACE_THREAD_SUSPEND:
                    thr_status[event.information_1].waiting = False
                    wait_q.remove(event.information_1, thr_status[event.information_1].priority)
                    if event.information_1 == thread_executing:
                        new_thread_ptr = wait_q.best_or_idle()

                case TraceEvents.TX_TRACE_TIME_SLICE:
                    # Round-robin, put the current executing thread at the end of the queue
                    wait_q.add(thread_executing, thr_status[thread_executing].priority)
                    next_ptr = wait_q.pop_best()
                    if next_ptr is not None and next_ptr != thread_executing:
                        if not thr_status[thread_executing].waiting:
                            thr_status[thread_executing].waiting = True
                            thr_status[thread_executing].waiting_start = self.get_timestamp(sequential, event.time_stamp, tick_freq)
                        new_thread_ptr = next_ptr
                    else:
                        wait_q.remove(thread_executing, thr_status[thread_executing].priority)
                case TraceEvents.TX_TRACE_ISR_EXIT:
                    new_thread_ptr = wait_q.best_or_idle()
                case TraceEvents.TX_TRACE_ISR_ENTER:
                    if thread_executing != THREAD_POINTER_IDLE and thread_executing != THREAD_POINTER_IRQ:
                        if not thr_status[thread_executing].waiting:
                            thr_status[thread_executing].waiting = True
                            thr_status[thread_executing].waiting_start = self.get_timestamp(sequential, event.time_stamp, tick_freq)
                        wait_q.add_front(thread_executing, thr_status[thread_executing].priority)
                    new_thread_ptr = THREAD_POINTER_IRQ
                case _:
                    pass

            if thread_executing != new_thread_ptr:
                # a new thread has started, block can be created for last thread.
                thr_status[new_thread_ptr].start_timestamp = self.get_timestamp(sequential, event.time_stamp, tick_freq)
                # save old threads run
                thr_status[thread_executing].runs.append((thr_status[thread_executing].start_timestamp,
                                                          self.get_timestamp(sequential, event.time_stamp, tick_freq) -
                                                          thr_status[thread_executing].start_timestamp))
                if thr_status[new_thread_ptr].waiting:
                    thr_status[new_thread_ptr].waiting = False
                    thr_status[new_thread_ptr].waits.append((thr_status[new_thread_ptr].waiting_start,
                                                             self.get_timestamp(sequential, event.time_stamp, tick_freq) -
                                                             thr_status[new_thread_ptr].waiting_start))

                # set new thread initial values
                thr_status[new_thread_ptr].active = True

                # reset old thread
                thr_status[thread_executing].active = False
                thr_status[thread_executing].start_timestamp = 0
                thr_status[thread_executing].last_timestamp = 0

                #change thread_executing
                thread_executing = new_thread_ptr

            thr_status[thread_executing].last_timestamp = self.get_timestamp(sequential, event.time_stamp, tick_freq)
            self.increse_seq_timestamp()


        # manual entry for the last executing thread
        if new_thread_ptr != THREAD_POINTER_IRQ:
            thr_status[thread_executing].runs.append((thr_status[thread_executing].start_timestamp,
                                                      final_timestamp - thr_status[thread_executing].start_timestamp))
        else:
            thr_status[thread_executing].runs.append((thr_status[thread_executing].start_timestamp,
                                                      1))

        # Add waiting threads that never got to execute
        for thread in thr_status:
            if thr_status[thread].waiting:
                thr_status[thread].waits.append((thr_status[thread].waiting_start,
                                                         final_timestamp -
                                                         thr_status[thread].waiting_start))
        self.plot(first_timstamp, final_timestamp, n_threads, thr_status)

        pass

    def plot(self, first_timestamp: int, final_timestamp: int, n_threads: int, thr_status: dict[Any, Any]):
        fig, ax = plt.subplots()

        y_offset = np.linspace(0, n_threads, n_threads)
        i = -0.5
        y_size = 1
        labels = []
        for thread in thr_status:
            ax.broken_barh(thr_status[thread].waits, (i, y_size), color=("tab:olive", 0.3))
            ax.broken_barh(thr_status[thread].runs, (i, y_size), color=("tab:blue", 0.8))

            labels.append(thr_status[thread].name)
            i += 1
        ax.set_xlim(first_timestamp * 0.999, final_timestamp * 1.001)
        ax.set_yticks(range(n_threads),
                      labels=labels)
        ax.set_ylim(-1, n_threads)
        ax.invert_yaxis()
        ax.set_title("Thread executions")

        plt.show()

    def get_first_valid_event(self) -> int:
        i = 0
        while self.trace_events[i].event_id == TraceEvents.TX_TRACE_NO_EVENT:
            i += 1
        return i