CXX := g++
CXXFLAGS := -Wall -Weffc++ -std=c++11 -g -c -Iinclude
LDFLAGS := -g

# List of object files corresponding to assignment classes
OBJS := bin/Main.o \
	bin/Server.o \
	bin/Model.o \
	bin/GPU.o \
	bin/MemoryBlock.o \
	bin/Request.o \
	bin/SchedulingPolicy.o

# Default target
all: bin/server

# Link rule: links all compiled object files into bin/server
bin/server: $(OBJS) 
	$(CXX) $(LDFLAGS) $(OBJS) -o bin/server

# Compilation rule: compiles each src/*.cpp into bin/*.o
bin/%.o: src/%.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

# Clean rule: removes all compiled object files and the server executable
clean:
	@echo "Started clean..."
	rm -f bin/*.o bin/server
	@echo "Finished clean."

.PHONY: all clean
