/**
 * Creates ONE short Google Form for students (about 2 minutes) for the
 * BU-CSC 325 Campus Meal Demand project. Every question feeds a number in the model.
 *
 * HOW TO USE (2 minutes):
 *   1. Go to https://script.google.com and click "New project".
 *   2. Delete the sample code, paste this whole file, and click Save.
 *   3. Make sure "createSurvey" is selected in the toolbar, then click Run.
 *   4. Approve the permission prompt (it only creates the form in YOUR Drive).
 *   5. Open "Execution log" at the bottom: copy the link to SHARE.
 * Responses are collected in a linked Google Sheet in your Drive.
 */
function createSurvey() {
  var form = FormApp.create('Babcock Cafeteria Survey (2 minutes)');
  form.setDescription(
    'We are BU-CSC 325 students building a system that helps the cafeteria cook the right amount ' +
    'of food: less waste and no running out. It is anonymous (no names or emails) and takes about 2 minutes.');
  form.setCollectEmail(false);
  form.setProgressBar(true);
  form.setConfirmationMessage('Thank you! You just helped reduce food waste on campus.');

  // Q1: plan type (off-campus students finish here)
  var plan = form.addMultipleChoiceItem().setTitle('Which meal plan are you on?').setRequired(true);

  var meals = form.addPageBreakItem().setTitle('Your cafeteria meals');

  form.addMultipleChoiceItem().setTitle('Are you on a special (dietician-approved) diet?')
      .setChoiceValues(['Yes', 'No']).setRequired(true);

  form.addGridItem()
      .setTitle('In a normal lecture week, how many days do you eat each meal at the cafeteria?')
      .setRows(['Breakfast', 'Lunch', 'Supper'])
      .setColumns(['Never', '1-2 days', '3-4 days', '5-6 days', 'Every day'])
      .setRequired(true);

  form.addCheckboxItem().setTitle('On Saturdays (Sabbath), which meals do you usually eat at the cafeteria?')
      .setChoiceValues(['Breakfast', 'Lunch', 'Supper', 'None']);

  form.addCheckboxItem().setTitle('On Sundays, which meals do you usually eat at the cafeteria?')
      .setChoiceValues(['Breakfast', 'Lunch', 'Supper', 'None']);

  form.addGridItem()
      .setTitle('What time do you usually get to the cafeteria?')
      .setRows(['Breakfast (8-10am)', 'Lunch (12-2pm)', 'Supper (5-7pm)'])
      .setColumns(['First 30 min', 'Second 30 min', 'Third 30 min', 'Last 30 min', "I don't go"]);

  form.addMultipleChoiceItem().setTitle('During exam weeks, I eat at the cafeteria...')
      .setChoiceValues(['More often', 'About the same', 'Less often']);

  form.addScaleItem().setTitle('When it rains, how likely are you to skip a cafeteria meal?')
      .setBounds(1, 5).setLabels('Very unlikely', 'Very likely');

  form.addGridItem()
      .setTitle('How much do you like these cafeteria dishes? (optional)')
      .setRows(['Rice (jollof, fried, white)', 'Beans (porridge, plain)', 'Swallow (eba, amala, poundo) with soup',
                'Yam (fried, boiled, pottage)', 'Spaghetti', 'Akara / moi-moi with pap', 'Cornflakes and bread'])
      .setColumns(['1 - Dislike', '2', '3', '4', '5 - Love it', "Don't eat it"]);

  // Students without a meal plan skip straight to the end
  plan.setChoices([
    plan.createChoice('3 meals a day', meals),
    plan.createChoice('2 meals a day', meals),
    plan.createChoice('No meal plan / I live off campus', FormApp.PageNavigationType.SUBMIT)
  ]);

  var sheet = SpreadsheetApp.create('Babcock Cafeteria Survey (responses)');
  form.setDestination(FormApp.DestinationType.SPREADSHEET, sheet.getId());
  // Share the full link: short forms.gle links can fail to open on some phones
  Logger.log('Link to SHARE with students: ' + form.getPublishedUrl());
  Logger.log('Short link (may not open on some phones): ' + form.shortenFormUrl(form.getPublishedUrl()));
  Logger.log('Link to EDIT the form:       ' + form.getEditUrl());
  Logger.log('Responses spreadsheet:       ' + sheet.getUrl());
}
