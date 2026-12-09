#!/usr/bin/env python

"""Traffic generation functions for CARLA simulation"""

import logging
from numpy import random

import carla

# Global variables to track spawned actors
vehicles_list = []
walkers_list = []
all_id = []

def setup_traffic_manager(client, world, seed=42):
    """
    Configure the traffic manager with fixed settings.
    
    Args:
        client: CARLA client instance
        world: CARLA world instance
        seed: Random seed for deterministic behavior (default: 42)
    
    Returns:
        traffic_manager: Configured traffic manager instance
    """
    traffic_manager = client.get_trafficmanager(8000)
    traffic_manager.set_global_distance_to_leading_vehicle(2.5)
    traffic_manager.set_synchronous_mode(True)
    traffic_manager.set_random_device_seed(seed)
    traffic_manager.set_hybrid_physics_mode(True)
    traffic_manager.set_hybrid_physics_radius(70.0)
    
    logging.info("Traffic manager configured with seed=%d, hybrid mode enabled", seed)
    return traffic_manager


def spawn_vehicles(client, world, traffic_manager, num_vehicles):
    """
    Spawn vehicles in the world.
    
    Args:
        client: CARLA client instance
        world: CARLA world instance
        traffic_manager: Traffic manager instance
        num_vehicles: Number of vehicles to spawn
    
    Returns:
        list: IDs of spawned vehicles
    """
    global vehicles_list
    
    # Get all vehicle blueprints
    blueprints = world.get_blueprint_library().filter('vehicle.*')
    blueprints = sorted(blueprints, key=lambda bp: bp.id)
    
    # Get spawn points
    spawn_points = world.get_map().get_spawn_points()
    number_of_spawn_points = len(spawn_points)
    
    if num_vehicles < number_of_spawn_points:
        random.shuffle(spawn_points)
    elif num_vehicles > number_of_spawn_points:
        logging.warning('Requested %d vehicles, but only %d spawn points available', 
                       num_vehicles, number_of_spawn_points)
        num_vehicles = number_of_spawn_points
    
    # Prepare batch spawn commands
    SpawnActor = carla.command.SpawnActor
    SetAutopilot = carla.command.SetAutopilot
    FutureActor = carla.command.FutureActor
    
    batch = []
    for n, transform in enumerate(spawn_points):
        if n >= num_vehicles:
            break
        
        blueprint = random.choice(blueprints)
        
        if blueprint.has_attribute('color'):
            color = random.choice(blueprint.get_attribute('color').recommended_values)
            blueprint.set_attribute('color', color)
        
        if blueprint.has_attribute('driver_id'):
            driver_id = random.choice(blueprint.get_attribute('driver_id').recommended_values)
            blueprint.set_attribute('driver_id', driver_id)
        
        blueprint.set_attribute('role_name', 'autopilot')
        
        # Spawn vehicle and set autopilot
        batch.append(SpawnActor(blueprint, transform)
                    .then(SetAutopilot(FutureActor, True, traffic_manager.get_port())))
    
    # Execute batch spawn
    for response in client.apply_batch_sync(batch, True):
        if response.error:
            logging.error(response.error)
        else:
            vehicles_list.append(response.actor_id)
    
    logging.info('Spawned %d vehicles', len(vehicles_list))
    return vehicles_list


def spawn_walkers(client, world, num_walkers):
    """
    Spawn pedestrian walkers in the world.
    
    Args:
        client: CARLA client instance
        world: CARLA world instance
        num_walkers: Number of walkers to spawn
    
    Returns:
        tuple: (walkers_list, all_id) - List of walker dicts and all actor IDs
    """
    global walkers_list, all_id
    
    # Get walker blueprints
    blueprints_walkers = world.get_blueprint_library().filter('walker.pedestrian.*')
    
    # Walker behavior settings
    percentage_pedestrians_running = 0.0
    percentage_pedestrians_crossing = 0.0
    
    # 1. Get random spawn locations
    spawn_points = []
    for i in range(num_walkers):
        spawn_point = carla.Transform()
        loc = world.get_random_location_from_navigation()
        if loc is not None:
            spawn_point.location = loc
            spawn_points.append(spawn_point)
    
    # 2. Spawn walker actors
    batch = []
    walker_speed = []
    for spawn_point in spawn_points:
        walker_bp = random.choice(blueprints_walkers)
        
        if walker_bp.has_attribute('is_invincible'):
            walker_bp.set_attribute('is_invincible', 'false')
        
        if walker_bp.has_attribute('speed'):
            if random.random() > percentage_pedestrians_running:
                # Walking speed
                walker_speed.append(walker_bp.get_attribute('speed').recommended_values[1])
            else:
                # Running speed
                walker_speed.append(walker_bp.get_attribute('speed').recommended_values[2])
        else:
            walker_speed.append(0.0)
        
        batch.append(carla.command.SpawnActor(walker_bp, spawn_point))
    
    results = client.apply_batch_sync(batch, True)
    walker_speed2 = []
    for i in range(len(results)):
        if results[i].error:
            logging.error(results[i].error)
        else:
            walkers_list.append({"id": results[i].actor_id})
            walker_speed2.append(walker_speed[i])
    walker_speed = walker_speed2
    
    # 3. Spawn walker controllers
    batch = []
    walker_controller_bp = world.get_blueprint_library().find('controller.ai.walker')
    for i in range(len(walkers_list)):
        batch.append(carla.command.SpawnActor(walker_controller_bp, carla.Transform(), 
                                             walkers_list[i]["id"]))
    
    results = client.apply_batch_sync(batch, True)
    for i in range(len(results)):
        if results[i].error:
            logging.error(results[i].error)
        else:
            walkers_list[i]["con"] = results[i].actor_id
    
    # 4. Collect all IDs
    for i in range(len(walkers_list)):
        all_id.append(walkers_list[i]["con"])
        all_id.append(walkers_list[i]["id"])
    
    all_actors = world.get_actors(all_id)
    
    # Wait for tick to ensure transforms are received
    world.tick()
    
    # 5. Start walker controllers
    world.set_pedestrians_cross_factor(percentage_pedestrians_crossing)
    for i in range(0, len(all_id), 2):
        all_actors[i].start()
        all_actors[i].go_to_location(world.get_random_location_from_navigation())
        all_actors[i].set_max_speed(float(walker_speed[int(i/2)]))
    
    # Give walkers time to initialize and start moving (critical in synchronous mode)
    logging.info('Initializing %d walkers...', len(walkers_list))
    for _ in range(20):
        world.tick()
    
    logging.info('Spawned %d walkers', len(walkers_list))
    return walkers_list, all_id


def generate_traffic(client, world, num_vehicles=30, num_walkers=10, seed=42):
    """
    Main function to generate traffic (vehicles and walkers) in the CARLA world.
    
    Args:
        client: CARLA client instance (connected to localhost:2000)
        world: CARLA world instance
        num_vehicles: Number of vehicles to spawn (default: 30)
        num_walkers: Number of pedestrian walkers to spawn (default: 10)
        seed: Random seed for reproducibility (default: 42)
    
    Returns:
        tuple: (traffic_manager, vehicles_list, walkers_list, all_id)
    """
    # Set random seed
    random.seed(seed)
    
    # Setup traffic manager
    traffic_manager = setup_traffic_manager(client, world, seed)

    # Spawn walkers
    walkers, walker_ids = spawn_walkers(client, world, num_walkers)

    # Spawn vehicles
    vehicles = spawn_vehicles(client, world, traffic_manager, num_vehicles)
    

    # Set global speed behavior
    traffic_manager.global_percentage_speed_difference(30.0)
    
    logging.info('Traffic generation complete: %d vehicles, %d walkers', 
                len(vehicles), len(walkers))
    
    return traffic_manager, vehicles, walkers, walker_ids


def cleanup_traffic(client, world):
    """
    Clean up all spawned traffic actors.
    
    Args:
        client: CARLA client instance
        world: CARLA world instance
    """
    global vehicles_list, walkers_list, all_id
    
    # Stop walker controllers
    if all_id:
        all_actors = world.get_actors(all_id)
        for i in range(0, len(all_id), 2):
            if i < len(all_actors):
                all_actors[i].stop()
    
    # Destroy vehicles
    if vehicles_list:
        logging.info('Destroying %d vehicles', len(vehicles_list))
        client.apply_batch([carla.command.DestroyActor(x) for x in vehicles_list])
    
    # Destroy walkers
    if all_id:
        logging.info('Destroying %d walkers', len(walkers_list))
        client.apply_batch([carla.command.DestroyActor(x) for x in all_id])
    
    # Reset lists
    vehicles_list = []
    walkers_list = []
    all_id = []
    
    logging.info('Traffic cleanup complete')
