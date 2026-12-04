%[text] ### 1. Load RL Starter Code
clc;

panda_rl_starter_code %[output:08a53b40]
%[text] ### `2. Robot and Task Configuration`
cfg.robot = robot;
cfg.eeName = eeName;
cfg.q0 = qReady(:);
cfg.fingers = [gripperOpening gripperOpening];

armBodies = robot.Bodies(cellfun( ...
    @(b) strcmp(b.Joint.Type,'revolute'), robot.Bodies));

assert(numel(armBodies) == 7);

limits = cellfun(@(b) b.Joint.PositionLimits, ...
    armBodies, 'UniformOutput', false);

limits = vertcat(limits{:});

cfg.qMin = limits(:,1);
cfg.qMax = limits(:,2);

% Task parameters
cfg.radiusRange = [0.045 0.060];
cfg.centerAngleRange = [-0.2 0.2];
cfg.direction = 1;
cfg.progressCap = 0.15;

% Safety parameters
cfg.jointMargin = 0.10;
cfg.sigmaSafe = 0.05;

% Reward parameters
cfg.weights = [1000 1000 5 1 5 5];
cfg.rewardThreshold = -10;
cfg.failurePenalty = 50;

% Randomization
circleStream = RandStream('mt19937ar', ...
    'Seed',cfg.trainSeed);
%[text] ### **3. Table Geometry and Collision Setup**
% Initialize the helper-function interface.
h = helper_functions();

% Create table geometry and collision object.
[cfg.table,cfg.tableCollision] = h.createTable();

%%\ Table information

fprintf('\n========== TABLE CONFIGURATION ==========\n'); %[output:7ee9aa21]

fprintf('Robot base link: %s\n',robot.BaseName); %[output:586297c5]

fprintf('Table length: %.3f m\n',cfg.table.length); %[output:78fdb08c]
fprintf('Table width: %.3f m\n',cfg.table.width); %[output:76ac1f5a]
fprintf('Table thickness: %.3f m\n',cfg.table.thickness); %[output:8584902a]

%%\ Initial collision inspection

selfHit = h.checkSelfCollision(cfg,cfg.q0);
tableHit = h.checkTableCollision(cfg,cfg.q0);
combinedHit = h.checkCollision(cfg,cfg.q0);

fprintf('\nInitial collision inspection:\n'); %[output:404c2723]
fprintf('Self collision: %d\n',selfHit); %[output:2492c40f]
fprintf('Table collision: %d\n',tableHit); %[output:24248220]
fprintf('Combined collision: %d\n',combinedHit); %[output:871d8d40]

%%\ Visualize Panda Robot and Table

% Complete robot configuration.
qFull = [cfg.q0.' cfg.fingers];

% ---------------------------------------------------------
% 1. Display robot using ORIGINAL visualization settings
% ---------------------------------------------------------

show(robot,qFull,'Visuals','on','Collisions','off');

hold on;

% Get the axes created by show().
ax = gca;

% ---------------------------------------------------------
% 2. Define tabletop geometry
% ---------------------------------------------------------

x = cfg.table.xLimits;
y = cfg.table.yLimits;

zBottom = cfg.table.bottomZ;
zTop = cfg.table.topZ;

% Table vertices.
vertices = [
    x(1) y(1) zBottom;
    x(2) y(1) zBottom;
    x(2) y(2) zBottom;
    x(1) y(2) zBottom;
    x(1) y(1) zTop;
    x(2) y(1) zTop;
    x(2) y(2) zTop;
    x(1) y(2) zTop
];

% Table faces.
faces = [
    1 2 3 4;
    5 6 7 8;
    1 2 6 5;
    2 3 7 6;
    3 4 8 7;
    4 1 5 8
];

% ---------------------------------------------------------
% 3. Add tabletop to the SAME robot axes
% ---------------------------------------------------------

patch(ax, ...
    'Vertices',vertices, ...
    'Faces',faces, ...
    'FaceColor',[0.53 0.39 0.26], ...
    'EdgeColor',[0.25 0.20 0.15], ...
    'LineWidth',0.8);

% ---------------------------------------------------------
% 4. Configure visualization
% ---------------------------------------------------------

xlim(ax,[-0.45 0.95]);
ylim(ax,[-0.55 0.55]);
zlim(ax,[-0.2 1.0]);

xlabel(ax,'X (m)');
ylabel(ax,'Y (m)');
zlabel(ax,'Z (m)');

title(ax,'Franka Panda Table Collision Environment');

grid(ax,'on');

view(ax,135,25);

hold(ax,'off');

drawnow;
%[text] ### `4. Observation and Action Specifications`
obsInfo = rlNumericSpec([28 1]);
obsInfo.Name = 'Panda path observations';

actInfo = rlNumericSpec([7 1], ...
    'LowerLimit', -cfg.maxIncrement*ones(7,1), ...
    'UpperLimit',  cfg.maxIncrement*ones(7,1));

actInfo.Name = 'Arm joint increments';
%[text] ### `5. Create RL Environment`
resetFcn = @() h.reset(cfg,circleStream);

stepFcn = @(action,info) h.step(action,info,cfg);

env = rlFunctionEnv( ...
    obsInfo, ...
    actInfo, ...
    stepFcn, ...
    resetFcn);

disp(env); %[output:5e5f54de]
%[text] ### 6. Environment Configuration Summary

fprintf('\n========== RL ENVIRONMENT SUMMARY ==========\n'); %[output:345b9431]

fprintf('Task:                  %s\n',cfg.task); %[output:9bb0f9e1]
fprintf('Simulation time step:  %.3f s\n',cfg.dt); %[output:293d81d7]
fprintf('Maximum episode steps: %d\n',cfg.maxSteps); %[output:7694e8d0]
fprintf('Maximum joint change:  %.4f rad\n',cfg.maxIncrement); %[output:945334b2]

fprintf('Observation dimension: %d\n',obsInfo.Dimension(1)); %[output:4a6e3d0f]
fprintf('Action dimension:      %d\n',actInfo.Dimension(1)); %[output:17d9ebdd]

fprintf('Position tolerance:    %.3f m\n',cfg.posTol); %[output:71d90527]
fprintf('Circle radius range:   %.3f - %.3f m\n', ... %[output:group:17cb7598] %[output:334a8893]
    cfg.radiusRange(1),cfg.radiusRange(2)); %[output:group:17cb7598] %[output:334a8893]

fprintf('Table top height:      %.3f m\n',cfg.table.topZ); %[output:84144ac0]

fprintf('Training seed:         %d\n',cfg.trainSeed); %[output:90d41ffe]
fprintf('Evaluation seed:       %d\n',cfg.evalSeed); %[output:36ed529e]

fprintf('============================================\n'); %[output:52e70a67]

disp(env); %[output:715058e3]



